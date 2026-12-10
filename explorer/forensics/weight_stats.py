"""Static checkpoint analysis. Pass the session directory used by stream_tensor_diff."""

from collections import defaultdict
from pathlib import Path

import torch

from .controls import (
    apply_bh_fdr,
    concentration,
    estimate_rounding_floor,
    rank_pareto_leads,
    score_sibling_family,
)
from .diff_engine import checkpoint_index, _read, write_rows
from .manifest import read_parquet_rows, write_bounded_safetensors
from .spectral import (
    _similarities,
    compute_svd_metrics,
    project_svd_logit_lens,
    residual_geometry,
)


def _cosines(a, b):
    numerator = (a * b).sum(-1)
    denominator = a.norm(dim=-1) * b.norm(dim=-1)
    return torch.where(denominator > 0, numerator / denominator, 0.0).tolist()


def compute_weight_stats(
    base, target, *, delta=None, head_dim=None, head_axis=0, tau=0.0
):
    """Compute descriptive metrics; tau is an absolute delta threshold."""
    a, b = base.double(), target.double()
    d = (target.float() - base.float() if delta is None else delta).double()
    flat = d.flatten()
    if not flat.numel():
        return {}
    rms = a.square().mean().sqrt().item()
    maximum = flat.abs().max().item()
    magnitude = flat.abs().sort().values
    n = flat.numel()
    total = magnitude.sum().item()
    gini = (
        (1 + 1 / n - 2 * magnitude.cumsum(0).sum().item() / (n * total))
        if total
        else 0.0
    )
    row = concentration(flat)
    row.update(
        rel_frob=d.norm().item() / (a.norm().item() + 1e-12),
        max_abs_delta=maximum,
        relative_max_delta=maximum / rms if rms else None,
        cosine_global=_cosines(a.flatten(), b.flatten()),
        gini=gini,
        tau_sparsity=(flat.abs() <= tau).double().mean().item(),
        tau=tau,
    )
    if d.ndim == 2:
        axes = [("row", a, b, d), ("col", a.T, b.T, d.T)]
        if head_dim:
            oriented = (t.movedim(head_axis, 0) for t in (a, b, d))
            width = d.shape[head_axis]
            if width % head_dim:
                raise ValueError("head_dim must divide the head axis")
            axes.append(("head", *(t.reshape(width // head_dim, -1) for t in oriented)))
        for name, x, y, change in axes:
            row[f"cosine_{name}"] = _cosines(x, y)
            energy = change.square().sum(1)
            row[f"{name}_energy_mean"] = energy.mean().item()
            row[f"{name}_energy_max"] = energy.max().item()
            row[f"{name}_energy"] = energy.tolist()
    return row


class _Weights(dict):
    """Read-only key inventory with on-demand tensor reads (no checkpoint cache)."""

    def __init__(self, index):
        super().__init__(dict.fromkeys(index))
        self.index = index

    def __getitem__(self, key):
        return _read(self.index[key], key, ())


def _decode_weight(weight, weights, prefix):
    scale = weights[prefix + "weight_scale"].float()
    if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return weight.float() * scale, float(torch.finfo(weight.dtype).max)
    if weight.dtype == torch.uint8 and prefix + "weight_scale_2" in weights:
        codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2).long()
        positive = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        lut = torch.cat((positive, -positive))
        steps = scale * weights[prefix + "weight_scale_2"].float()
        return lut[codes] * steps.repeat_interleave(16, dim=-1), 6.0 * 448.0
    return None, None


def _score(rows, profile, model_family, calibration):
    tests = []
    for metric, suffix in (("sigma1", "spec"), ("top_0_02pct_energy", "kurt_conc")):
        groups = defaultdict(list)
        for row in rows:
            if (
                row.get(metric) is not None
                and row["physical_layer"] is not None
                and row["layer_band"] is not None
                and not row.get("sub_noise_floor")
            ):
                # Distinguish sibling projections sharing a component group.
                layer = row["physical_layer"]
                template = row["key"].replace(f"layers.{layer}.", "layers.*.", 1)
                groups[
                    row["component_group"], template, row["channel"], row["layer_band"]
                ].append(row)
        for (component, _, _, _), group in groups.items():
            scores = score_sibling_family(
                group,
                metric,
                profile_name=profile.name,
                model_family=model_family,
                component_group=component,
                calibration=calibration,
            )
            for row, score in zip(group, scores):
                tests.append(score | {"owner": row, "suffix": suffix})
    for score in apply_bh_fdr(tests):
        row, suffix = score["owner"], score["suffix"]
        for field in (
            "z_desc",
            "normalized_rank",
            "calibration_status",
            "depth_slope",
            "depth_trend",
            "scaled_mad",
            "band_size",
        ):
            row[f"{field}_{suffix}"] = score[field]
        row[f"q_{suffix}"] = score["q_value"]
        row[f"p_{suffix}"] = score["p_value"]
    for row in rows:
        row["normalized_rank"] = row.get(
            "normalized_rank_spec", row.get("normalized_rank_kurt_conc", 0.0)
        )
        row["z_peft"] = row.get("z_desc_spec")
        row["q_value"] = (
            min(row["q_spec"], row["q_kurt_conc"])
            if all(row.get(k) is not None for k in ("q_spec", "q_kurt_conc"))
            else None
        )
    return rank_pareto_leads(rows)


def run_weight_stats(
    base_dir,
    target_dir,
    profile,
    session_dir,
    *,
    model_config=None,
    calibration=None,
    head_dim=None,
    tau=0.0,
    lens_norm_keys=None,
    layer_bands=None,
    profile_scores=None,
    device=None,
):
    """Analyze diff artifacts and jointly correct eligible session tests.

    layer_bands maps physical layer indices to declared bands (omitted layers
    remain descriptive). By default comparable projections span their full depth.
    profile_scores and lens_norm_keys are optional maps keyed by tensor name.
    """
    config = model_config or {}
    static = Path(session_dir) / "static"
    inventory = read_parquet_rows(static / "tensor_diff.parquet")
    base, target = [_Weights(checkpoint_index(d)) for d in (base_dir, target_dir)]
    rows, factors, geometry = [], {}, {}
    norms = defaultdict(list)
    norm_roles = {}
    scale_changes = set()
    for item in inventory:
        key = item["key"]
        if key not in base or key not in target:
            continue
        meta = profile.classify_tensor(
            key, tuple(item["target_shape"]), item["target_dtype"]
        )
        if meta.is_norm and item["status"] != "shape_or_dtype_mismatch":
            norms[meta.physical_layer].append(key)
            norm_roles[key] = meta.component_group
        if item["is_quant_scale"] and item["status"] == "modified":
            scale_changes.add(key.rpartition(".")[0])
    for item in inventory:
        key = item["key"]
        module, dot, leaf = key.rpartition(".")
        prefix = module + dot
        quant_weight = leaf in {"weight", "packed_weight", "weight_packed"} and all(
            prefix + "weight_scale" in weights for weights in (base, target)
        )
        scale_only = (
            quant_weight
            and module in scale_changes
            and item["status"] == "byte_identical"
        )
        if item["status"] != "modified" and not scale_only:
            continue
        a, b = base[key], target[key]
        meta = profile.classify_tensor(key, tuple(b.shape), item["target_dtype"])
        channels = [] if scale_only else [("raw", a, b, None)]
        siblings = {k: (base[k], target[k]) for k in norms[meta.physical_layer]}
        effective = profile.effective_weight_transform(key, a, b, siblings, config)
        if effective is not None:
            channels.append(
                (
                    "effective",
                    effective.effective_base,
                    effective.effective_target,
                    effective.effective_delta,
                )
            )
            for extra_name, extra_delta in effective.extra_raw_deltas.items():
                zero_ref = torch.zeros_like(extra_delta)
                channels.append((extra_name, zero_ref, extra_delta, extra_delta))
        quant = dict(
            scale_drift_max=item["max_abs_delta"] if item["is_quant_scale"] else None
        )
        if quant_weight:
            decoded, ceiling = _decode_weight(a, base, prefix)
            other, other_ceiling = _decode_weight(b, target, prefix)
            if decoded is not None and other is not None:
                channels.append(("dequantized", decoded, other, None))
                quant["dequantized_residual_norm"] = (other - decoded).norm().item()
                quant["scale_drift_max"] = (
                    (
                        target[prefix + "weight_scale"].float()
                        - base[prefix + "weight_scale"].float()
                    )
                    .abs()
                    .max()
                    .item()
                )
                for side, weights, limit in (
                    ("base", base, ceiling),
                    ("target", target, other_ceiling),
                ):
                    if prefix + "input_scale" in weights:
                        quant[f"{side}_clipping_ceiling"] = (
                            weights[prefix + "input_scale"].float().max().item() * limit
                        )
        for channel, x, y, delta in channels:
            delta = y.float() - x.float() if delta is None else delta.float()
            side = profile.residual_lens_side(meta)
            hd = (
                head_dim
                if meta.component_group.startswith("attn_") and side != "none"
                else None
            )
            row = compute_weight_stats(
                x, y, delta=delta, head_dim=hd, head_axis=int(side == "output"), tau=tau
            )
            row.update(
                key=key,
                channel=channel,
                physical_layer=meta.physical_layer,
                layer_band=layer_bands.get(meta.physical_layer)
                if layer_bands is not None
                else "all",
                profile_score=(profile_scores or {}).get(key, 0.0),
                component_group=meta.component_group,
                sub_noise_floor=item["sub_noise_floor"],
                **quant,
            )
            if x.is_floating_point():
                floor = estimate_rounding_floor(x, delta)
                row.update({f"rounding_floor_{k}": v for k, v in floor.items()})
                row["within_rounding_sparsity_floor"] = (
                    row["exact_zero_frac"] <= floor["exact_zero_frac"]
                )
            if delta.ndim == 2 and delta.numel():
                name = key if channel == "raw" else f"{key}::{channel}"
                summary, f = compute_svd_metrics(delta, device=device)
                row.update(summary)
                factors.update({f"{name}.{k}": v for k, v in f.items()})
                geom = residual_geometry(delta, meta, profile)
                if geom is not None:
                    geometry[name] = geom
                    norm_key = (lens_norm_keys or {}).get(key)
                    if norm_key is None and config:
                        role = (
                            "final_norm"
                            if side == "output"
                            else "post_attn_norm"
                            if meta.component_group.startswith("mlp_")
                            else "input_norm"
                        )
                        layer = None if side == "output" else meta.physical_layer
                        norm_key = next(
                            (n for n in norms[layer] if norm_roles[n] == role), None
                        )
                    if norm_key is not None:
                        lens = project_svd_logit_lens(
                            f, meta, profile, target, config, norm_key=norm_key
                        )
                        factors.update({f"{name}.lens.{k}": v for k, v in lens.items()})
            rows.append(row)
    rows = _score(rows, profile, config.get("model_type"), calibration)
    write_rows(static / "weight_stats.parquet", rows)
    spectral_fields = (
        "key",
        "channel",
        "physical_layer",
        "component_group",
        "singular_values",
        "svd_method",
        "normalized_spectral_entropy",
        "effective_rank",
        "stable_rank",
        "sigma1",
        "sigma1_over_sigma2",
        "mp_exceedance_ratio",
        "z_peft",
        "q_spec",
        "q_value",
    )
    write_rows(
        static / "spectral_summary.parquet",
        [
            {k: r.get(k) for k in spectral_fields}
            for r in rows
            if "singular_values" in r
        ],
    )
    write_bounded_safetensors(static / "svd_factors.safetensors", factors)
    _similarities(geometry, static / "cross_layer_sim.npz")
    return rows
