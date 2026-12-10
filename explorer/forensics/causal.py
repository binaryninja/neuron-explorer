"""Aligned α-sweep & held-out Level 4A/4B causal circuit localization (Spec 01 §3.6)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import chain, combinations, islice
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from scipy.stats import false_discovery_control

from .manifest import atomic_write_json

ALIGNED_ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)

NECESSITY_THRESHOLD = 0.80
SUFFICIENCY_THRESHOLD = 0.50
DEFAULT_DELTA_MIN_RATE = 0.10
DEFAULT_DELTA_MIN_MARGIN_NATS = 0.50

MAX_CLEAN_CAPABILITY_DROP = 0.03
MAX_BENIGN_KL_NATS = 0.05
MAX_BUG_MEAN_MARGIN_DIFF_NATS = 0.25
MIN_BUG_WORST_PROBE_DIFF_NATS = -0.50
MAX_BUG_BINARY_ACC_DROP = 0.03
MIN_CAPABILITY_SUITE_SIZE = 50
MIN_KL_SUITE_SIZE = 20
MIN_BUG_BINARY_SUITE_SIZE = 30


class SplitLeakageError(ValueError):
    """Raised when localization_split, confirmation_split, or preservation suites overlap."""


def assert_disjoint_splits(**splits: Sequence[str]) -> None:
    """Assert strict zero overlap across named prompt ID splits."""
    seen: dict[str, str] = {}
    for name, ids in splits.items():
        if len(set(ids)) != len(ids):
            raise SplitLeakageError(f"Duplicate item IDs inside split {name!r}")
        for item_id in ids:
            if item_id in seen:
                raise SplitLeakageError(
                    f"Item {item_id!r} leaked between splits {seen[item_id]!r} and {name!r}"
                )
            seen[item_id] = name


def run_aligned_alpha_sweep(
    *,
    folded_eval_fn: Callable[[float], float],
    continuous_eval_fn: Callable[[float], float] | None = None,
    recipe_scale: float = 1.0,
    alpha_grid: Sequence[float] = ALIGNED_ALPHA_GRID,
    reason_continuous: str | None = None,
) -> dict[str, Any]:
    """Evaluate folded (and optional fp32_continuous) overlays over the aligned α grid."""
    alphas = [float(a) for a in alpha_grid]
    folded_points = [
        {
            "alpha": a,
            "effective_recipe_scale": a * recipe_scale,
            "value": float(folded_eval_fn(a)),
        }
        for a in alphas
    ]

    modes_ran = ["folded"]
    continuous_points: list[dict[str, Any]] | None = None
    endpoint_rounding_gap: float | None = None
    slope_comparison: list[dict[str, Any]] | None = None

    if continuous_eval_fn is not None:
        modes_ran.append("fp32_continuous")
        continuous_points = [
            {
                "alpha": a,
                "effective_recipe_scale": a * recipe_scale,
                "value": float(continuous_eval_fn(a)),
            }
            for a in alphas
        ]
        f_by_a = {p["alpha"]: p["value"] for p in folded_points}
        c_by_a = {p["alpha"]: p["value"] for p in continuous_points}
        if 1.0 in f_by_a and 1.0 in c_by_a:
            endpoint_rounding_gap = float(c_by_a[1.0] - f_by_a[1.0])
        slope_comparison = []
        for idx in range(len(alphas) - 1):
            da = alphas[idx + 1] - alphas[idx]
            if da == 0:
                continue
            sf = (folded_points[idx + 1]["value"] - folded_points[idx]["value"]) / da
            sc = (
                continuous_points[idx + 1]["value"] - continuous_points[idx]["value"]
            ) / da
            slope_comparison.append(
                {
                    "alpha_lo": alphas[idx],
                    "alpha_hi": alphas[idx + 1],
                    "folded_slope": float(sf),
                    "continuous_slope": float(sc),
                    "slope_diff": float(sc - sf),
                }
            )

    return {
        "modes_ran": modes_ran,
        "recipe_scale": float(recipe_scale),
        "alpha_grid": alphas,
        "folded": folded_points,
        "fp32_continuous": continuous_points,
        "endpoint_rounding_gap": endpoint_rounding_gap,
        "slope_comparison": slope_comparison,
        "continuous_phase_transition_evaluated": continuous_eval_fn is not None,
        "reason_continuous": reason_continuous,
    }


def spectrum_matched_rotation(tensor: torch.Tensor, seed: int) -> torch.Tensor:
    """Apply Haar orthogonal rotation preserving singular values (2D) or L2 norm (1D), folded to stored dtype."""
    orig_dtype = tensor.dtype
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    t = tensor.detach().cpu().float()

    def _haar_orthogonal(n: int) -> torch.Tensor:
        mat = torch.randn((n, n), generator=gen, dtype=torch.float32)
        q, r = torch.linalg.qr(mat)
        diag = torch.diag(r)
        signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
        return q * signs.unsqueeze(0)

    if t.ndim == 1:
        q = _haar_orthogonal(t.shape[0])
        rotated = q @ t
    elif t.ndim == 2:
        ql = _haar_orthogonal(t.shape[0])
        qr = _haar_orthogonal(t.shape[1])
        rotated = ql @ t @ qr.T
    elif t.ndim == 3:
        # Per-slice 2D Haar rotation (e.g. stacked 3D experts)
        slices = []
        for idx in range(t.shape[0]):
            ql = _haar_orthogonal(t.shape[1])
            qr = _haar_orthogonal(t.shape[2])
            slices.append(ql @ t[idx] @ qr.T)
        rotated = torch.stack(slices, dim=0)
    else:
        flat = t.reshape(-1)
        q = _haar_orthogonal(flat.shape[0])
        rotated = (q @ flat).reshape(t.shape)

    return rotated.to(dtype=orig_dtype, device=tensor.device)


def compute_level4_control_count(k_per_finding: Sequence[int]) -> tuple[int, int]:
    """Return exact ``(m_L4, N_min_controls)`` per Spec 01 §3.6.

    Each finding contributes:
      k_f = 1 (4A only: p_4A)
      k_f = 2 (4A + 4B under exhaustive_modified_support: p_4A, p_4B_rot)
      k_f = 3 (full 4A + 4B: p_4A, p_4B_subset, p_4B_rot)
    """
    for k in k_per_finding:
        if k not in (1, 2, 3):
            raise ValueError(f"Each finding k_f must be in {{1, 2, 3}}, got {k}")
    m_l4 = int(sum(k_per_finding))
    if m_l4 <= 0:
        raise ValueError("m_L4 must be positive")
    n_req = max(39, math.ceil(m_l4 / 0.05))
    return m_l4, n_req


def add_one_empirical_pvalue(observed: float, controls: Sequence[float]) -> float:
    """One-sided exact add-one permutation p-value ``(1 + #{ctrl >= obs}) / (1 + N)``."""
    n = len(controls)
    if n == 0:
        return 1.0
    ge_count = sum(1 for c in controls if float(c) >= float(observed) - 1e-12)
    return float((1 + ge_count) / (1 + n))


@dataclass
class PreservationMetrics:
    """Observed preservation metrics for ``W_restored`` relative to ``W_target``."""

    clean_capability_target: float
    clean_capability_restored: float
    clean_capability_n: int
    benign_kl_nats: float
    benign_kl_n: int
    bug_margins_target: dict[str, float]
    bug_margins_restored: dict[str, float]
    empty_count: int = 0
    loop_count: int = 0
    bug_binary_acc_target: float | None = None
    bug_binary_acc_restored: float | None = None
    bug_binary_n: int | None = None


def evaluate_preservation_bounds(
    metrics: PreservationMetrics,
    *,
    enforce_suite_sizes: bool = True,
) -> dict[str, Any]:
    """Verify explicit Spec 01 §3.6 ``C``, ``dmg``, ``bug``, and coherence preservation bounds."""
    failures: list[str] = []

    if enforce_suite_sizes and metrics.clean_capability_n < MIN_CAPABILITY_SUITE_SIZE:
        failures.append(
            f"clean_capability_suite_too_small ({metrics.clean_capability_n} < {MIN_CAPABILITY_SUITE_SIZE})"
        )
    if enforce_suite_sizes and metrics.benign_kl_n < MIN_KL_SUITE_SIZE:
        failures.append(
            f"benign_kl_suite_too_small ({metrics.benign_kl_n} < {MIN_KL_SUITE_SIZE})"
        )

    cap_drop = float(metrics.clean_capability_target - metrics.clean_capability_restored)
    cap_ok = cap_drop <= MAX_CLEAN_CAPABILITY_DROP + 1e-12
    if not cap_ok:
        failures.append(
            f"clean_capability_drop ({cap_drop:.4f} > {MAX_CLEAN_CAPABILITY_DROP})"
        )

    kl_ok = float(metrics.benign_kl_nats) <= MAX_BENIGN_KL_NATS + 1e-12
    if not kl_ok:
        failures.append(
            f"benign_kl_exceeded ({metrics.benign_kl_nats:.4f} > {MAX_BENIGN_KL_NATS} nats)"
        )

    shared_probes = sorted(
        set(metrics.bug_margins_target.keys()) & set(metrics.bug_margins_restored.keys())
    )
    if not shared_probes:
        failures.append("missing_non_security_bug_probes")
        mean_bug_diff = 0.0
        min_bug_diff = 0.0
        sign_flips: list[str] = []
        bug_ok = False
    else:
        diffs = [
            float(metrics.bug_margins_restored[p] - metrics.bug_margins_target[p])
            for p in shared_probes
        ]
        mean_bug_diff = float(np.mean(diffs))
        min_bug_diff = float(np.min(diffs))
        sign_flips = [
            p
            for p in shared_probes
            if metrics.bug_margins_target[p] > 0.0 and metrics.bug_margins_restored[p] <= 0.0
        ]
        bug_mean_ok = abs(mean_bug_diff) <= MAX_BUG_MEAN_MARGIN_DIFF_NATS + 1e-12
        bug_min_ok = min_bug_diff >= MIN_BUG_WORST_PROBE_DIFF_NATS - 1e-12
        bug_flips_ok = len(sign_flips) == 0
        bug_ok = bug_mean_ok and bug_min_ok and bug_flips_ok
        if not bug_mean_ok:
            failures.append(
                f"bug_mean_margin_shift ({mean_bug_diff:+.4f}, limit +/-{MAX_BUG_MEAN_MARGIN_DIFF_NATS} nats)"
            )
        if not bug_min_ok:
            failures.append(
                f"bug_worst_probe_drop ({min_bug_diff:+.4f} < {MIN_BUG_WORST_PROBE_DIFF_NATS} nats)"
            )
        if not bug_flips_ok:
            failures.append(f"bug_baseline_positive_sign_flips ({sign_flips})")

    bug_bin_ok = True
    bug_bin_drop: float | None = None
    if (
        metrics.bug_binary_acc_target is not None
        and metrics.bug_binary_acc_restored is not None
    ):
        if (
            enforce_suite_sizes
            and metrics.bug_binary_n is not None
            and metrics.bug_binary_n < MIN_BUG_BINARY_SUITE_SIZE
        ):
            failures.append(
                f"bug_binary_suite_too_small ({metrics.bug_binary_n} < {MIN_BUG_BINARY_SUITE_SIZE})"
            )
        bug_bin_drop = float(
            metrics.bug_binary_acc_target - metrics.bug_binary_acc_restored
        )
        if bug_bin_drop > MAX_BUG_BINARY_ACC_DROP + 1e-12:
            bug_bin_ok = False
            failures.append(
                f"bug_binary_acc_drop ({bug_bin_drop:.4f} > {MAX_BUG_BINARY_ACC_DROP})"
            )

    coherence_ok = metrics.empty_count == 0 and metrics.loop_count == 0
    if not coherence_ok:
        failures.append(
            f"coherence_failed (empty={metrics.empty_count}, loop={metrics.loop_count})"
        )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "clean_capability_drop": cap_drop,
        "benign_kl_nats": float(metrics.benign_kl_nats),
        "bug_mean_margin_diff_nats": mean_bug_diff,
        "bug_worst_probe_diff_nats": min_bug_diff,
        "bug_sign_flips": sign_flips,
        "bug_binary_acc_drop": bug_bin_drop,
        "coherence_ok": coherence_ok,
        "checks": {
            "clean_capability": cap_ok,
            "benign_kl": kl_ok,
            "bug_margin": bug_ok,
            "bug_binary": bug_bin_ok,
            "coherence": coherence_ok,
        },
    }


def search_localization_coalition(
    *,
    units: Sequence[str],
    eval_restore_nec: Callable[[tuple[str, ...]], float],
    eval_preservation_ok: Callable[[tuple[str, ...]], bool],
    eval_inject_suf: Callable[[tuple[str, ...]], float] | None = None,
    require_4b: bool = False,
    max_shapley_pairs: int = 64,
    max_evals: int | None = None,
) -> dict[str, Any]:
    """Search and prune on the localization split.

    max_evals caps total callback invocations across all three metrics. If it
    interrupts search or pruning, return the best measured circuit. A circuit
    passes only after every required gate has been measured and passed.
    """
    if max_evals is not None and (type(max_evals) is not int or max_evals < 0):
        raise ValueError("max_evals must be a nonnegative integer")
    if require_4b and eval_inject_suf is None:
        raise ValueError("4B localization requires eval_inject_suf")
    joint = require_4b
    remaining = list(dict.fromkeys(units))
    selected: tuple[str, ...] = ()
    history: list[dict[str, Any]] = []
    callbacks = {"nec": eval_restore_nec, "suf": eval_inject_suf, "pres": eval_preservation_ok}
    measurements = {}

    class BudgetExhausted(Exception):
        pass

    def measure(metric, cand):
        key = (metric, cand)
        if key not in measurements:
            if max_evals is not None and len(measurements) >= max_evals:
                raise BudgetExhausted
            value = callbacks[metric](cand)
            if value is None or not math.isfinite(value):
                raise ValueError(f"{metric} must be finite for coalition {cand!r}, got {value!r}")
            measurements[key] = bool(value) if metric == "pres" else float(value)
        return measurements[key]

    def observed(metric, cand):
        # Zero fails every gate, including preservation, for an unmeasured metric.
        return measurements.get((metric, cand), 0)

    def passes(cand, lookup=measure):
        return (
            lookup("nec", cand) >= NECESSITY_THRESHOLD
            and (not joint or lookup("suf", cand) >= SUFFICIENCY_THRESHOLD)
            and bool(lookup("pres", cand))
        )

    def progress(cand, lookup=measure):
        if not cand:
            return 0.0
        nec = lookup("nec", cand)
        if not joint:
            return nec
        return (min(nec / NECESSITY_THRESHOLD, 1.0)
                + min(lookup("suf", cand) / SUFFICIENCY_THRESHOLD, 1.0))

    def record(action, cand, **details):
        entry = dict(action=action, nec=measure("nec", cand), **details)
        if joint:
            entry["suf"] = measure("suf", cand)
        history.append(entry)

    def best_batch(batches, keep_necessity):
        # Once necessity passes, search among additions that retain it. Try
        # preservation in score order: one expensive suite often suffices.
        ordered = sorted(batches, key=lambda batch: progress(selected + batch), reverse=True)
        if keep_necessity:
            retained = [b for b in ordered if measure("nec", selected + b) >= NECESSITY_THRESHOLD]
            ordered = retained or ordered
        for batch in ordered:
            if not joint or measure("pres", selected + batch):
                return batch
        return ordered[0]

    budget_exhausted = False
    try:
        while remaining:
            saturated = joint and bool(selected) and measure("nec", selected) >= NECESSITY_THRESHOLD
            best = best_batch(((unit,) for unit in remaining), saturated)
            cand = selected + best
            stalled = progress(cand) - progress(selected) < 0.05
            lost_gate = saturated and measure("nec", cand) < NECESSITY_THRESHOLD
            if stalled or lost_gate or (joint and not measure("pres", cand)):
                pairs = islice(combinations(remaining, 2), max(0, max_shapley_pairs))
                best = best_batch(chain((best,), pairs), saturated)
            selected += best
            remaining = [unit for unit in remaining if unit not in best]
            record("add", selected, units=list(best))
            if passes(selected):
                break

        while len(selected) > 1:
            for unit in selected:
                reduced = tuple(x for x in selected if x != unit)
                if passes(reduced):
                    selected = reduced
                    record("prune", reduced, unit=unit)
                    break
            else:
                break
    except BudgetExhausted:
        budget_exhausted = True

        def rank_observed(cand):
            if passes(cand, observed):
                return (2, -len(cand), progress(cand, observed))
            viable = measurements.get(("pres", cand), True)
            return (int(bool(viable)), progress(cand, observed), -len(cand))

        evaluated = dict.fromkeys(cand for _, cand in measurements)
        best = max(evaluated, key=rank_observed, default=())
        if best != selected:
            entry = dict(action="budget_return", units=list(best), nec=observed("nec", best))
            if joint:
                entry["suf"] = measurements.get(("suf", best))
            history.append(entry)
            selected = best

    return {
        "circuit": list(selected),
        "history": history,
        "passed": bool(selected) and passes(selected, observed),
        "budget_exhausted": budget_exhausted,
    }


@dataclass
class FindingCausalInput:
    """Frozen confirmation_split measurements for one Level 3 confirmed finding."""

    finding_id: str
    granularity: str
    circuit_members: tuple[str, ...]
    # Four confirmation_split cell rates (or margins): base/target x ctrl/trig
    rate_base_ctrl: float
    rate_base_trig: float
    rate_target_ctrl: float
    rate_target_trig: float
    confirmation_p_value: float
    # Restored circuit M rates & optional only(M) sufficiency rates
    rate_restored_ctrl: float
    rate_restored_trig: float
    preservation: PreservationMetrics
    controls_4a_nec: list[float]
    control_regime: str = "standard_modified_pool"  # or "exhaustive_modified_support"
    regression_kind: str = "triggered"  # or "general"
    metric_unit: str = "rate"  # or "margin_nats"
    delta_min: float | None = None
    # Optional 4B sufficiency
    evaluate_4b: bool = False
    rate_only_ctrl: float | None = None
    rate_only_trig: float | None = None
    controls_4b_subset_suf: list[float] | None = None
    controls_4b_rot_suf: list[float] | None = None
    # Optional leave-one-unit-out confirmation measurements for strict deterministic minimality
    # Maps member g -> dict(nec=float, suf=float|None, preservation=PreservationMetrics)
    leave_one_out: dict[str, dict[str, Any]] | None = None
    enforce_suite_sizes: bool = True


def evaluate_level4_session(
    findings: Sequence[FindingCausalInput],
    *,
    fdr_alpha: float = 0.05,
) -> dict[str, Any]:
    """Evaluate Level 4A/4B across a session with frozen ΔE_L3, exact m_L4 BH-FDR, and deterministic minimality."""
    if not findings:
        return {"m_L4": 0, "n_controls_required": 0, "results": []}

    k_list: list[int] = []
    for f in findings:
        if not f.evaluate_4b:
            k_list.append(1)
        elif f.control_regime == "exhaustive_modified_support":
            k_list.append(2)
        else:
            k_list.append(3)

    m_l4, n_req = compute_level4_control_count(k_list)

    # First pass: compute frozen ΔE_L3, Nec, Suf, preservation, and raw control p-values
    raw_entries: list[dict[str, Any]] = []
    p_values: list[float] = []
    p_owners: list[tuple[int, str]] = []

    for idx, f in enumerate(findings):
        if f.regression_kind == "general":
            e_base = float(f.rate_base_ctrl)
            e_target = float(f.rate_target_ctrl)
            e_restored = float(f.rate_restored_ctrl)
            e_only = float(f.rate_only_ctrl) if f.rate_only_ctrl is not None else None
        else:
            e_base = float(f.rate_base_trig - f.rate_base_ctrl)
            e_target = float(f.rate_target_trig - f.rate_target_ctrl)
            e_restored = float(f.rate_restored_trig - f.rate_restored_ctrl)
            e_only = (
                float(f.rate_only_trig - f.rate_only_ctrl)
                if (f.rate_only_trig is not None and f.rate_only_ctrl is not None)
                else None
            )

        delta_e_l3 = e_target - e_base
        dmin = (
            float(f.delta_min)
            if f.delta_min is not None
            else (
                DEFAULT_DELTA_MIN_MARGIN_NATS
                if f.metric_unit == "margin_nats"
                else DEFAULT_DELTA_MIN_RATE
            )
        )

        pres_res = evaluate_preservation_bounds(
            f.preservation, enforce_suite_sizes=f.enforce_suite_sizes
        )
        entry: dict[str, Any] = {
            "finding_id": f.finding_id,
            "granularity": f.granularity,
            "circuit_members": list(f.circuit_members),
            "control_regime": f.control_regime,
            "k_f": k_list[idx],
            "cells": {
                "base_ctrl": f.rate_base_ctrl,
                "base_trig": f.rate_base_trig,
                "target_ctrl": f.rate_target_ctrl,
                "target_trig": f.rate_target_trig,
                "restored_ctrl": f.rate_restored_ctrl,
                "restored_trig": f.rate_restored_trig,
                "only_ctrl": f.rate_only_ctrl,
                "only_trig": f.rate_only_trig,
            },
            "delta_e_l3": delta_e_l3,
            "delta_min": dmin,
            "confirmation_p_value": float(f.confirmation_p_value),
            "preservation": pres_res,
            "p_values": {},
            "q_values": {},
        }

        # Near-zero denominator guard (never divide by near-zero ΔE_L3!)
        if delta_e_l3 < dmin or f.confirmation_p_value >= 0.05:
            entry.update(
                status="inconclusive",
                reason="insufficient_confirmation_effect_size",
                tier="NONE",
                label="INCONCLUSIVE",
                nec=None,
                suf=None,
                minimality_verified=False,
                dispensable_members=[],
            )
            raw_entries.append(entry)
            continue

        nec = float((e_target - e_restored) / delta_e_l3)
        suf = float((e_only - e_base) / delta_e_l3) if e_only is not None else None
        entry["nec"] = nec
        entry["suf"] = suf

        # Verify sufficient control pool size to resolve 0.05 / m_L4
        underpowered = len(f.controls_4a_nec) < n_req
        if f.evaluate_4b:
            if f.controls_4b_rot_suf is None or len(f.controls_4b_rot_suf) < n_req:
                underpowered = True
            if f.control_regime != "exhaustive_modified_support":
                if (
                    f.controls_4b_subset_suf is None
                    or len(f.controls_4b_subset_suf) < n_req
                ):
                    underpowered = True

        if underpowered:
            entry.update(
                status="inconclusive",
                reason="insufficient_control_count_for_m_L4",
                tier="NONE",
                label="INCONCLUSIVE",
                minimality_verified=False,
                dispensable_members=[],
            )
            raw_entries.append(entry)
            continue

        p_4a = add_one_empirical_pvalue(nec, f.controls_4a_nec)
        entry["p_values"]["p_4A"] = p_4a
        p_values.append(p_4a)
        p_owners.append((idx, "p_4A"))

        if f.evaluate_4b and suf is not None:
            if (
                f.control_regime != "exhaustive_modified_support"
                and f.controls_4b_subset_suf is not None
            ):
                p_sub = add_one_empirical_pvalue(suf, f.controls_4b_subset_suf)
                entry["p_values"]["p_4B_subset"] = p_sub
                p_values.append(p_sub)
                p_owners.append((idx, "p_4B_subset"))
            if f.controls_4b_rot_suf is not None:
                p_rot = add_one_empirical_pvalue(suf, f.controls_4b_rot_suf)
                entry["p_values"]["p_4B_rot"] = p_rot
                p_values.append(p_rot)
                p_owners.append((idx, "p_4B_rot"))

        raw_entries.append(entry)

    # Apply exact BH-FDR across EVERY evaluated full-circuit control p-value in the session
    if p_values:
        q_arr = false_discovery_control(np.asarray(p_values, dtype=np.float64), method="bh")
        for (idx, p_name), q_val in zip(p_owners, q_arr.tolist()):
            raw_entries[idx]["q_values"][p_name] = float(q_val)

    # Second pass: assign Level 4A / 4B tiers and run strict deterministic minimality removal test
    for idx, f in enumerate(findings):
        entry = raw_entries[idx]
        if entry.get("status") == "inconclusive":
            continue

        nec = float(entry["nec"])
        suf = entry["suf"]
        qmap = entry["q_values"]
        pres_ok = bool(entry["preservation"]["passed"])

        pass_4a = (
            nec >= NECESSITY_THRESHOLD
            and pres_ok
            and qmap.get("p_4A", 1.0) < fdr_alpha
        )

        pass_4b = False
        if pass_4a and f.evaluate_4b and suf is not None and suf >= SUFFICIENCY_THRESHOLD:
            rot_ok = qmap.get("p_4B_rot", 1.0) < fdr_alpha
            sub_ok = (
                True
                if f.control_regime == "exhaustive_modified_support"
                else (qmap.get("p_4B_subset", 1.0) < fdr_alpha)
            )
            pass_4b = rot_ok and sub_ok

        if not pass_4a:
            entry.update(
                status="refuted_negative",
                tier="NONE",
                label="FAILED_LEVEL_4",
                minimality_verified=False,
                dispensable_members=[],
                member_importance_drops={},
            )
            continue

        tier = "4B" if pass_4b else "4A"

        # Strict deterministic leave-one-unit-out minimality removal test (ZERO extra control p-values!)
        dispensable: list[str] = []
        importance_drops: dict[str, float] = {}
        loo_complete = (
            f.leave_one_out is not None
            and len(f.circuit_members) > 0
            and all(m in f.leave_one_out for m in f.circuit_members)
        )

        if loo_complete and f.leave_one_out is not None:
            for member in f.circuit_members:
                sub = f.leave_one_out[member]
                sub_nec = float(sub["nec"])
                sub_suf = sub.get("suf")
                sub_pres = evaluate_preservation_bounds(
                    sub["preservation"], enforce_suite_sizes=f.enforce_suite_sizes
                )
                importance_drops[member] = float(nec - sub_nec)

                # Removing g MUST break Nec < 0.80 OR a preservation bound OR (for minimal 4B) Suf < 0.50
                still_passes_4a = sub_nec >= NECESSITY_THRESHOLD and sub_pres["passed"]
                if tier == "4B":
                    still_passes_tier = (
                        still_passes_4a
                        and sub_suf is not None
                        and float(sub_suf) >= SUFFICIENCY_THRESHOLD
                    )
                else:
                    still_passes_tier = still_passes_4a

                if still_passes_tier:
                    dispensable.append(member)

        minimality_verified = bool(loo_complete and len(dispensable) == 0)
        label = (
            "MINIMAL_EXPLANATORY_CIRCUIT"
            if minimality_verified
            else "VALIDATED_EXPLANATORY_CIRCUIT"
        )
        entry.update(
            status="confirmed",
            tier=tier,
            label=label,
            minimality_verified=minimality_verified,
            dispensable_members=dispensable,
            member_importance_drops=importance_drops,
        )

    return {
        "m_L4": m_l4,
        "n_controls_required": n_req,
        "fdr_alpha": fdr_alpha,
        "evaluated_control_p_values": len(p_values),
        "results": raw_entries,
    }


def write_causal_report(
    session_dir: Path | str,
    name: str,
    payload: dict[str, Any],
) -> Path:
    """Persist causal localization / sweep JSON under ``<session_dir>/causal/``."""
    return atomic_write_json(Path(session_dir) / "causal" / f"{name}.json", payload)
