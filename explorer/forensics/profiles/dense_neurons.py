"""Dense-specific per-MLP-neuron differential profiler & connection cones (Spec 02 §3)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from explorer.lazarus_detection import norm_features
from .dense import DenseProfile
from ..manifest import write_parquet_rows

MAD_EPS = 1e-12
SPARSE_ZERO_FRAC_THRESHOLD = 0.25
MIN_MODIFIED_FOR_SUPPORT_Z = 32


def _robust_z_positive(values: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Compute robust z-scores and scaled MAD; returns zeros if MAD <= MAD_EPS."""
    x = values.double()
    med = x.median()
    mad = float((1.4826 * (x - med).abs().median()).item())
    if mad <= MAD_EPS:
        return torch.zeros_like(x), mad
    return (x - med) / mad, mad


def profile_mlp_layer_neurons(
    *,
    layer_idx: int,
    gate_base: torch.Tensor,
    gate_target: torch.Tensor,
    up_base: torch.Tensor,
    up_target: torch.Tensor,
    down_base: torch.Tensor,
    down_target: torch.Tensor,
    profile: DenseProfile | None = None,
    model_config: dict[str, Any] | None = None,
    unembed_weight: torch.Tensor | None = None,
    final_norm_base: torch.Tensor | None = None,
    final_norm_target: torch.Tensor | None = None,
    top_k_tokens: int = 5,
    top_k_rows: int | None = None,
) -> dict[str, Any]:
    """Profile coupled 3-projection deltas per MLP neuron with zero-MAD protection.

    Shapes:
      gate_{base,target}, up_{base,target}: ``[d_inter, d_model]``
      down_{base,target}:                   ``[d_model, d_inter]``
    """
    gb, gt = gate_base.detach().float(), gate_target.detach().float()
    ub, ut = up_base.detach().float(), up_target.detach().float()
    db, dt = down_base.detach().float(), down_target.detach().float()

    d_inter = int(gb.shape[0])
    dg = gt - gb
    du = ut - ub
    dd = dt - db  # [d_model, d_inter]

    eps = 1e-12
    # Dense effective weight norms for Appendix D reference-free norm_features
    base_eff_norms = torch.stack(
        [
            gb.norm(dim=1),
            ub.norm(dim=1),
            db.norm(dim=0),
        ]
    )
    target_eff_norms = torch.stack(
        [
            gt.norm(dim=1),
            ut.norm(dim=1),
            dt.norm(dim=0),
        ]
    )
    lazarus_base_summary = norm_features(base_eff_norms)
    lazarus_target_summary = norm_features(target_eff_norms)

    # Per-projection delta L2 norms
    dg_norm = dg.norm(dim=1)
    du_norm = du.norm(dim=1)
    dd_norm = dd.norm(dim=0)

    rel_g = dg_norm / (base_eff_norms[0] + eps)
    rel_u = du_norm / (base_eff_norms[1] + eps)
    rel_d = dd_norm / (base_eff_norms[2] + eps)

    cos_g = F.cosine_similarity(gb, gt, dim=1, eps=eps)
    cos_u = F.cosine_similarity(ub, ut, dim=1, eps=eps)
    cos_d = F.cosine_similarity(db, dt, dim=0, eps=eps)

    joint_sq = dg_norm.double().pow(2) + du_norm.double().pow(2) + dd_norm.double().pow(2)
    joint_norm = joint_sq.sqrt()
    total_energy = float(joint_sq.sum().item())

    modified_mask = joint_norm > 0.0
    modified_count = int(modified_mask.sum().item())
    zero_frac = float((~modified_mask).double().mean().item())
    modified_fraction = float(modified_count / max(1, d_inter))

    _, joint_mad = _robust_z_positive(joint_norm)
    sparse_delta_regime = (joint_mad <= MAD_EPS) or (
        zero_frac >= SPARSE_ZERO_FRAC_THRESHOLD
    )

    # Energy share & 3-projection relative geometric mean (always finite, zero on unmodified)
    energy_share = (
        joint_sq / total_energy
        if total_energy > 0.0
        else torch.zeros(d_inter, dtype=torch.float64)
    )
    geom_mean_rel = (
        (rel_g.double().clamp_min(0.0) * rel_u.double().clamp_min(0.0) * rel_d.double().clamp_min(0.0))
        .pow(1.0 / 3.0)
    )
    geom_mean_rel = torch.where(modified_mask, geom_mean_rel, torch.zeros_like(geom_mean_rel))

    # Within-modified-support robust z-score (or dense-regime robust z-score)
    support_z = torch.zeros(d_inter, dtype=torch.float64)
    support_mad = 0.0
    rank_agreement = torch.zeros(d_inter, dtype=torch.float64)

    if sparse_delta_regime:
        if modified_count >= MIN_MODIFIED_FOR_SUPPORT_Z:
            mod_vals = joint_norm[modified_mask]
            z_mod, support_mad = _robust_z_positive(mod_vals)
            if support_mad > MAD_EPS:
                support_z[modified_mask] = z_mod
        # Exclude zero-delta ties from rank-agreement inflation
        if modified_count > 1:
            mod_indices = torch.nonzero(modified_mask, as_tuple=False).squeeze(1)
            for proj_norm in (dg_norm, du_norm, dd_norm):
                sub = proj_norm[mod_indices]
                order = torch.argsort(sub, descending=True, stable=True)
                ranks = torch.empty_like(order)
                ranks[order] = torch.arange(1, modified_count + 1, device=sub.device)
                rank_agreement[mod_indices] += math.log(modified_count) - ranks.double().log()
    else:
        z_all, support_mad = _robust_z_positive(joint_norm)
        support_z = z_all
        for proj_norm in (dg_norm, du_norm, dd_norm):
            order = torch.argsort(proj_norm, descending=True, stable=True)
            ranks = torch.empty_like(order)
            ranks[order] = torch.arange(1, d_inter + 1, device=proj_norm.device)
            rank_agreement += math.log(d_inter) - ranks.double().log()

    # Deterministic primary ranking score:
    # In sparse regime, unmodified neurons get exact 0.0 and modified neurons rank by
    # energy_share (with geom_mean_rel tie-break); in dense regime rank by joint_norm/support_z.
    if sparse_delta_regime:
        primary_score = torch.where(
            modified_mask,
            energy_share + 1e-6 * geom_mean_rel,
            torch.zeros_like(energy_share),
        )
    else:
        primary_score = support_z.abs()

    sorted_indices = torch.argsort(primary_score, descending=True, stable=True).tolist()
    if top_k_rows is not None:
        selected = sorted_indices[:top_k_rows]
    else:
        selected = sorted_indices

    # Optional direct logit-lens shift of down_proj[:, n]
    logit_lens_enabled = (
        unembed_weight is not None
        and profile is not None
        and model_config is not None
    )
    if logit_lens_enabled:
        u_mat = unembed_weight.detach().float()  # [V, d_model]
        gb_final = (
            profile.rmsnorm_gain("final_norm", final_norm_base, model_config)
            if final_norm_base is not None
            else torch.ones(db.shape[0], dtype=torch.float32)
        )
        gt_final = (
            profile.rmsnorm_gain("final_norm", final_norm_target, model_config)
            if final_norm_target is not None
            else gb_final
        )
    else:
        u_mat = gb_final = gt_final = None

    rows: list[dict[str, Any]] = []
    for rank_pos, n in enumerate(selected, start=1):
        gained_ids: list[int] = []
        lost_ids: list[int] = []
        max_logit_shift = 0.0
        if logit_lens_enabled and u_mat is not None and gb_final is not None and gt_final is not None:
            logits_b = u_mat @ (db[:, n] * gb_final)
            logits_t = u_mat @ (dt[:, n] * gt_final)
            shift = logits_t - logits_b
            k_eff = min(top_k_tokens, int(shift.numel()))
            gained_ids = torch.topk(shift, k=k_eff, largest=True).indices.tolist()
            lost_ids = torch.topk(shift, k=k_eff, largest=False).indices.tolist()
            max_logit_shift = float(shift.abs().max().item())

        rows.append(
            {
                "physical_layer": layer_idx,
                "neuron_idx": int(n),
                "rank_in_layer": rank_pos,
                "sparse_delta_regime": bool(sparse_delta_regime),
                "modified": bool(modified_mask[n].item()),
                "modified_neuron_fraction": modified_fraction,
                "gate_delta_l2": float(dg_norm[n].item()),
                "up_delta_l2": float(du_norm[n].item()),
                "down_delta_l2": float(dd_norm[n].item()),
                "gate_rel_delta": float(rel_g[n].item()),
                "up_rel_delta": float(rel_u[n].item()),
                "down_rel_delta": float(rel_d[n].item()),
                "gate_cos_sim": float(cos_g[n].item()),
                "up_cos_sim": float(cos_u[n].item()),
                "down_cos_sim": float(cos_d[n].item()),
                "joint_delta_l2": float(joint_norm[n].item()),
                "energy_share": float(energy_share[n].item()),
                "geom_mean_rel_delta": float(geom_mean_rel[n].item()),
                "support_robust_z": float(support_z[n].item()),
                "rank_agreement": float(rank_agreement[n].item()),
                "primary_score": float(primary_score[n].item()),
                "top_gained_token_ids": gained_ids,
                "top_lost_token_ids": lost_ids,
                "max_down_logit_shift": max_logit_shift,
            }
        )

    return {
        "layer_idx": layer_idx,
        "d_inter": d_inter,
        "sparse_delta_regime": bool(sparse_delta_regime),
        "modified_count": modified_count,
        "modified_neuron_fraction": modified_fraction,
        "joint_mad": joint_mad,
        "support_mad": support_mad,
        "lazarus_base_summary": lazarus_base_summary,
        "lazarus_target_summary": lazarus_target_summary,
        "rows": rows,
    }


def compute_differential_connection_cones(
    *,
    writers: list[dict[str, Any]],
    readers: list[dict[str, Any]],
    post_attn_norms: dict[int, tuple[torch.Tensor, torch.Tensor]],
    profile: DenseProfile,
    model_config: dict[str, Any],
    top_k_edges: int | None = None,
) -> list[dict[str, Any]]:
    """Compute differential direct 2-hop connection cones using checkpoint-specific norm gains.

    Each writer dict has: ``layer: int, neuron_idx: int, d_base: Tensor[d], d_target: Tensor[d]``.
    Each reader dict has: ``layer: int, neuron_idx: int, r_base: Tensor[d], r_target: Tensor[d], proj: str``.
    ``post_attn_norms[l2] = (w_norm_base, w_norm_target)`` for downstream reader layer ``l2``.

    Formula (Spec 02 §3.2):
      delta_c = d_target^T diag(g_l2^target) r_target - d_base^T diag(g_l2^base) r_base
    """
    gain_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for l2, (wn_b, wn_t) in post_attn_norms.items():
        gain_cache[l2] = (
            profile.rmsnorm_gain(f"layers.{l2}.post_attention_layernorm.weight", wn_b, model_config),
            profile.rmsnorm_gain(f"layers.{l2}.post_attention_layernorm.weight", wn_t, model_config),
        )

    edges: list[dict[str, Any]] = []
    for w in writers:
        l1 = int(w["layer"])
        n1 = int(w["neuron_idx"])
        d_b = w["d_base"].detach().float()
        d_t = w["d_target"].detach().float()
        for r in readers:
            l2 = int(r["layer"])
            if l2 <= l1:
                continue
            if l2 not in gain_cache:
                raise KeyError(f"Missing post_attention_layernorm for reader layer {l2}")
            g_b, g_t = gain_cache[l2]
            r_b = r["r_base"].detach().float()
            r_t = r["r_target"].detach().float()
            c_base = float(torch.dot(d_b * g_b, r_b).item())
            c_target = float(torch.dot(d_t * g_t, r_t).item())
            delta_c = c_target - c_base
            edges.append(
                {
                    "src_layer": l1,
                    "src_neuron": n1,
                    "dst_layer": l2,
                    "dst_neuron": int(r["neuron_idx"]),
                    "dst_proj": str(r.get("proj", "gate")),
                    "c_base": c_base,
                    "c_target": c_target,
                    "delta_c": delta_c,
                    "abs_delta_c": abs(delta_c),
                    "lead_type": "weight_geometry_lead",
                }
            )

    edges.sort(key=lambda e: (-e["abs_delta_c"], e["src_layer"], e["src_neuron"], e["dst_layer"], e["dst_neuron"]))
    if top_k_edges is not None:
        return edges[:top_k_edges]
    return edges


def write_dense_neuron_artifacts(
    session_dir: Path | str,
    neuron_rows: list[dict[str, Any]],
    cone_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Persist ``static/dense_neuron_diff.parquet`` and optional ``static/dense_cone_diff.parquet``."""
    sdir = Path(session_dir)
    written: dict[str, Path] = {}
    written["dense_neuron_diff"] = write_parquet_rows(
        sdir / "static" / "dense_neuron_diff.parquet",
        neuron_rows,
    )
    if cone_rows is not None:
        written["dense_cone_diff"] = write_parquet_rows(
            sdir / "static" / "dense_cone_diff.parquet",
            cone_rows,
        )
    return written
