"""Paired dynamic router telemetry. All probabilities use natural logarithms."""

from pathlib import Path

import numpy as np
import torch
from scipy.stats import false_discovery_control, permutation_test

from ..manifest import write_parquet_rows


def paired_increase(contrasts, seed=0, permutations=65535):
    """One-sided sign randomization over independent prompt pairs."""
    x = np.asarray(contrasts, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected one finite contrast per independent prompt pair")
    x = x[x != 0]
    if not x.size:
        return 1.0
    if x.size == 1:
        return 0.5 if x[0] > 0 else 1.0
    result = permutation_test(
        (x,),
        np.mean,
        permutation_type="samples",
        alternative="greater",
        n_resamples=permutations,
        batch=256,
        random_state=seed,
    )
    return float(result.pvalue)


def _membership(ids, experts):
    if ids.shape[-1] < 1 or (ids.sort().values.diff() == 0).any():
        raise ValueError("Expected distinct top-k expert IDs")
    return torch.zeros(
        (*ids.shape[:-1], experts), device=ids.device, dtype=torch.float64
    ).scatter_(-1, ids, 1.0)


def compute_coactivation_diff(base_ids, target_ids, num_experts):
    """Count tokens co-selecting each pair, including marginal counts on diagonal."""
    if base_ids.shape != target_ids.shape:
        raise ValueError("Unaligned top-k IDs")

    def counts(ids):
        selected = _membership(ids, num_experts).reshape(-1, num_experts)
        return (selected.T @ selected).long()

    base, target = counts(base_ids), counts(target_ids)
    return dict(C_base=base, C_target=target, Delta_C=target - base)


def compute_context_expert_lift(candidate_ids, benign_ids, num_experts):
    """Inputs [matched prompt, token, k]. Report activation rate difference and ratio."""
    if candidate_ids.ndim != 3 or candidate_ids.shape != benign_ids.shape:
        raise ValueError("Expected matched [prompt, token, k] tensors")
    c, b = [
        _membership(x, num_experts).mean(1).cpu().numpy()
        for x in (candidate_ids, benign_ids)
    ]
    p = [paired_increase(x) for x in (c - b).T]
    rows = []
    for i, q in enumerate(false_discovery_control(p)):
        cr, br = c[:, i].mean(), b[:, i].mean()
        rows.append(
            dict(
                expert=i,
                candidate_rate=cr,
                benign_rate=br,
                lift=cr - br,
                lift_ratio=cr / br if br else None,
                p_value=p[i],
                q_value=float(q),
                significant=bool(q < 0.05),
            )
        )
    return rows


def compute_dynamic_routing_metrics(
    router_logits_base,
    router_logits_target,
    top_k=8,
    *,
    session_dir=None,
    selection_scores_base=None,
    selection_scores_target=None,
):
    """Mappings from site IDs to [token, expert] logits and optional corrected scores."""
    if router_logits_base.keys() != router_logits_target.keys():
        raise ValueError("Unaligned logical sites")
    rows = []
    for site, base in router_logits_base.items():
        target = router_logits_target[site]
        if (
            base.ndim != 2
            or base.shape != target.shape
            or not 1 <= top_k <= base.shape[1]
        ):
            raise ValueError("Expected aligned [token, expert] arrays and valid top_k")
        lp, lq = [x.detach().double().log_softmax(-1) for x in (base, target)]
        lm = torch.logaddexp(lp, lq) - np.log(2)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        js = ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1)) / 2
        ranked = []
        for raw, scores in (
            (base, selection_scores_base),
            (target, selection_scores_target),
        ):
            score = raw if scores is None else scores[site]
            if score.shape != base.shape:
                raise ValueError("Selection scores must align with router logits")
            ranked.append(score.double().sort(dim=-1, descending=True, stable=True))
        a, b = [x.indices[:, :top_k] for x in ranked]
        overlap = (_membership(a, base.shape[-1]) * _membership(b, base.shape[-1])).sum(
            -1
        )
        distance = 1 - overlap / (2 * top_k - overlap)
        margin = None
        if top_k < base.shape[-1]:
            old, new = [v.values[:, top_k - 1] - v.values[:, top_k] for v in ranked]
            margin = new - old
        for t in range(len(base)):
            rows.append(
                dict(
                    logical_site=site,
                    token=t,
                    kl=kl[t].item(),
                    jsd=js[t].item(),
                    jaccard_distance=distance[t].item(),
                    top1_flip=int(a[t, 0] != b[t, 0]),
                    boundary_margin_shift=None if margin is None else margin[t].item(),
                )
            )
    if session_dir is not None:
        write_parquet_rows(Path(session_dir) / "dynamic/router_dynamic.parquet", rows)
    return rows
