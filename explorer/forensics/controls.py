"""Folded rounding diagnostics and calibrated, layer-relative lead scoring."""

import math

import numpy as np
import torch
from scipy.stats import rankdata, t, theilslopes

from .schemas import validate_payload

N_MIN_SIBLINGS = 10


def concentration(delta):
    x = delta.detach().double().reshape(-1)
    if not x.numel():
        return {}
    centered = x - x.mean()
    variance = centered.square().mean().item()
    energy = x.square().sort(descending=True).values
    total = energy.sum().item()
    result = dict(
        exact_zero_frac=(x == 0).double().mean().item(),
        kurtosis=centered.pow(4).mean().item() / variance**2 - 3 if variance else None,
    )
    for fraction, label in ((0.0002, "0_02"), (0.001, "0_1"), (0.01, "1")):
        count = math.ceil(x.numel() * fraction)
        result[f"top_{label}pct_energy"] = (
            energy[:count].sum().item() / total if total else 0.0
        )
    return result


def estimate_rounding_floor(base, delta, seed=0):
    """One reproducible Gaussian realization normalized to the observed RMS."""
    x = base.detach().cpu().float()
    noise = torch.randn(
        x.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32
    )
    if x.numel():
        noise *= (
            delta.detach().double().square().mean().sqrt().item()
            / noise.double().square().mean().sqrt().item()
        )
    folded = (x + noise).to(base.dtype).float() - x
    return concentration(folded)


def apply_bh_fdr(rows):
    """Adjust eligible tests together in-place; return rows in original order."""
    eligible = sorted(
        (r for r in rows if r.get("p_value") is not None), key=lambda r: r["p_value"]
    )
    for r in rows:
        r.update(q_value=None, lead_tier="descriptive_only")
    q = 1.0
    for i in reversed(range(len(eligible))):
        row = eligible[i]
        p = row["p_value"]
        if not 0 <= p <= 1:
            raise ValueError("Invalid calibrated probability")
        q = min(q, p * len(eligible) / (i + 1))
        row.update(
            q_value=q, lead_tier="level_1" if q < 0.05 else "calibrated_background"
        )
    return rows


def _tail(artifact, profile_name, model_family, group, metric, n):
    if artifact is None:
        return None
    validate_payload("calibration", artifact)
    if (
        artifact["profile_name"] != profile_name
        or artifact["model_family"] != model_family
        or artifact["n_fit"] < 6
        or artifact["n_val"] < 2
        or artifact.get("validated") is not True
        or artifact.get("frozen") is not True
    ):
        return None
    for band in artifact["bands"].get(group, []):
        low, high = band["band_size_bucket"]
        if not low <= n <= high or band["metric"] != metric:
            continue
        if n < N_MIN_SIBLINGS and not (
            low == high == n and band.get("zero_slope") is True
        ):
            continue
        if (
            band["df"] <= 0
            or band["scale"] <= 0
            or band["tail"] not in {"upper", "lower", "two_sided"}
        ):
            raise ValueError("Invalid calibrated Student-t tail")
        return band
    return None


def score_sibling_family(
    rows, metric, *, profile_name, model_family, component_group, calibration=None
):
    """Score one band of distinct layers. Bands freeze raw metric, t tail, and size range."""
    if not rows:
        return []
    x = np.array([r["physical_layer"] for r in rows], dtype=float)
    y = np.array([r[metric] for r in rows], dtype=float)
    n = len(y)
    if (
        not np.isfinite(x).all()
        or len(set(x)) != n
        or not np.isfinite(y).all()
        or any(
            r.get("component_group", component_group) != component_group for r in rows
        )
    ):
        raise ValueError(
            "Band requires distinct layers with finite observations from one component group"
        )
    tail = _tail(calibration, profile_name, model_family, component_group, metric, n)
    ranks = 1 - (rankdata(-y, method="min") - 1) / n
    result = []
    for i, original in enumerate(rows):
        row = dict(
            original,
            band_size=n,
            p_value=None,
            normalized_rank=float(ranks[i]),
            z_desc=None,
            depth_slope=None,
            depth_trend=None,
            scaled_mad=None,
        )
        result.append(row)
        if n < N_MIN_SIBLINGS and not tail:
            row["calibration_status"] = "unsupported_small_band"
            continue
        keep = np.arange(n) != i
        if not keep.any():
            row["calibration_status"] = "unsupported_small_band"
            continue
        slope = (
            0.0
            if n < N_MIN_SIBLINGS or (tail and tail.get("zero_slope"))
            else theilslopes(y[keep], x[keep]).slope
        )
        residual = y[keep] - slope * x[keep]
        intercept = np.median(residual)
        trend = intercept + slope * x[i]
        mad = 1.4826 * np.median(abs(residual - intercept))
        row.update(
            depth_slope=float(slope), depth_trend=float(trend), scaled_mad=float(mad)
        )
        if mad <= 1e-12:
            row["calibration_status"] = "zero_mad"
            continue
        z = float((y[i] - trend) / mad)
        row.update(z_desc=z, calibration_status="uncalibrated_no_benign_roster")
        if tail:
            standardized = (z - tail.get("loc", 0.0)) / tail["scale"]
            direction = tail["tail"]
            if direction == "lower":
                standardized = -standardized
            if direction == "two_sided":
                standardized = abs(standardized)
            p = t.sf(standardized, tail["df"]) * (2 if direction == "two_sided" else 1)
            row.update(p_value=float(p), calibration_status="calibrated")
    return apply_bh_fdr(result)


def rank_pareto_leads(rows):
    """Assign non-dominated fronts separately within commensurable ranking modes."""
    groups = {}
    for source in rows:
        row = dict(source)
        qs = [row.get("q_spec"), row.get("q_kurt_conc")]
        if all(q is not None for q in qs) and not row.get("sub_noise_floor"):
            mode = "calibrated"
            axes = [-math.log10(max(q, np.finfo(float).tiny)) for q in qs]
            tier = "level_1" if min(qs) < 0.05 else "calibrated_background"
        else:
            mode, tier = "descriptive_fallback", "descriptive_only"
            z = row.get("z_desc_spec", row.get("z_desc"))
            kurt = row.get("kurtosis")
            axes = [
                abs(z) if z is not None else row.get("normalized_rank", 0.0),
                kurt if kurt is not None else row.get("top_0_02pct_energy", 0.0),
            ]
        axes.extend([row.get("rel_frob") or 0.0, row.get("profile_score") or 0.0])
        groups.setdefault(mode, []).append(
            (np.array(axes), row | dict(ranking_mode=mode, lead_tier=tier))
        )
    result = []
    for group in groups.values():
        front = 1
        while group:
            points = np.stack([a for a, _ in group])
            remaining = []
            for point, row in group:
                if np.any(
                    np.all(points >= point, axis=1) & np.any(points > point, axis=1)
                ):
                    remaining.append((point, row))
                else:
                    result.append(row | {"pareto_rank": front})
            group = remaining
            front += 1
    return result
