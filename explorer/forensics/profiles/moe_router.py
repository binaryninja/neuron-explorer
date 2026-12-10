"""Affine expert-pair geometry for a single discovered router layer."""

from pathlib import Path
from collections.abc import Mapping
import torch
from safetensors import safe_open
from ..diff_engine import checkpoint_index
from .moe import MoEStandardProfile


def _parameters(source, layer):
    profile = MoEStandardProfile()
    index = source if isinstance(source, Mapping) else checkpoint_index(Path(source))
    params = {}
    for key in index:
        meta = profile.classify_tensor(key, (), "")
        if meta.physical_layer != layer or not meta.component_group.startswith(
            "moe_router"
        ):
            continue
        if meta.component_group in params:
            raise ValueError(f"Ambiguous router parameter {key}")
        if isinstance(source, Mapping):
            tensor = source[key]
        else:
            with safe_open(index[key], framework="pt", device="cpu") as shard:
                tensor = shard.get_tensor(key)
        params[meta.component_group] = tensor.detach().cpu().double()
    w = params["moe_router"]
    if w.ndim != 2:
        raise ValueError("Expected router weight [experts, hidden]")
    b, c = [
        params.get(key, w.new_zeros(w.shape[0]))
        for key in ("moe_router_bias", "moe_router_correction_bias")
    ]
    if b.shape != w.shape[:1] or c.shape != b.shape:
        raise ValueError("Expected one bias per expert")
    transforms = {
        name: params["moe_router_" + name].item()
        for name in ("global_scale", "softcap")
        if "moe_router_" + name in params
    }
    return w, b, c, transforms


def analyze_static_router_layer(
    base, target, layer, hidden=None, *, global_scale=1.0, softcap=None
):
    """Evaluate pairwise margins at supplied residuals (at the origin by default).

    Optional verified transforms apply scale then tanh softcap to affine scores.
    """
    w, b, c, base_transforms = _parameters(base, layer)
    v, a, e, target_transforms = _parameters(target, layer)
    if w.shape != v.shape:
        raise ValueError("Incompatible router dimensions")
    h = w.new_zeros(w.shape[1]) if hidden is None else torch.as_tensor(hidden).to(w)
    dw, db, dc = v - w, a - b, e - c

    def pairs(x):
        return x.unsqueeze(-1) - x.unsqueeze(-2)

    def transform(x, transforms):
        x = x * transforms.get("global_scale", global_scale)
        cap = transforms.get("softcap", softcap)
        if cap is None:
            return x
        if cap <= 0:
            raise ValueError("softcap must be positive")
        return cap * torch.tanh(x / cap)

    shift = h @ dw.T + db + dc
    relative = shift - shift.mean(dim=-1, keepdim=True)
    u, s, vh = torch.linalg.svd(dw, full_matrices=False)
    return dict(
        row_norm_delta=v.norm(dim=1) - w.norm(dim=1),
        row_cosine=torch.nn.functional.cosine_similarity(w, v),
        bias_shift_norm=(db + dc).norm(),
        bias_margin_shift=pairs(db).abs(),
        correction_margin_shift=pairs(dc).abs(),
        boundary_shift=torch.cdist(dw, dw, compute_mode="donot_use_mm_for_euclid_dist"),
        affine_margin_shift=pairs(shift),
        favored=relative > 0,
        suppressed=relative < 0,
        nonlinear_margin_shift=pairs(transform(h @ v.T + a + e, target_transforms))
        - pairs(transform(h @ w.T + b + c, base_transforms)),
        U=u,
        singular_values=s,
        V=vh.T,
        residual_lens_side="input",
    )
