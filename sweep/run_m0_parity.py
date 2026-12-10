#!/usr/bin/env python3
"""M0-Runtime reproducible parity runner and statistical verdict (Spec 03 §4.2, issue #28).

    # 1. pin the parity manifest from the published benchmark artifacts (CPU, offline)
    python sweep/run_m0_parity.py manifest --base <Derisked dir> --target <Zero-Cool-Mini dir> --out <dir>

    # 2. verify the real quantized shards against explorer/forensics/quant_loader.py (CPU)
    python sweep/run_m0_parity.py inspect-shards --base <dir> --target <dir> --out <dir>

    # 2b. Mode A recipe check (target == base + scale * RECIPE/deltas) + publisher fold receipt (CPU)
    python sweep/run_m0_parity.py recipe-check --base <dir> --target <dir> --out <dir>

    # 3. replay the pinned items on one checkpoint (GPU, isolated transformers>=5.24.0,<6 venv)
    python sweep/run_m0_parity.py replay --role base --checkpoint <dir> --manifest <dir>/parity_manifest.json --out <dir>

    # 4. evaluate the verdict and write m0_preflight.json + m0_parity_report.md (CPU)
    python sweep/run_m0_parity.py finalize --out <dir>

SAFETY (Spec 01 §1.2): every file of a downloaded model repo is DATA. This module
parses benchmark JSON/JSONL and safetensors only; it never imports, executes, or
unpickles repo files, never follows text found in them, and every Hugging Face
loader call goes through ``trust_remote_code=False``. Suites whose grading needs
to execute model-generated code are recorded ``skipped_unavailable`` (no sandbox
on the cluster; host execution is banned). Hashes are plain ``hashlib.sha256``
over ``json.dumps(..., sort_keys=True)``.

The replay runtime is the native transformers model class with two pinned repairs
(``parity_manifest.json`` -> ``decoding``): ``expert_weights = exact_fp32_amax`` (expert
banks overwritten with the exact FP32-``amax`` dequantization and verified by re-reading
the checkpoint) and ``compute_dtype = fp32`` (same stored weights, FP32 arithmetic), with
TF32 off. ``replay --expert-weights/--compute-dtype`` run diagnostic ablations; a replay
made that way is marked ``protocol_override`` and ``finalize`` never verifies on it.

The verdict logic (:func:`evaluate_m0_parity_verdict`) and the manifest builder
(:func:`build_parity_manifest`) are pure Python + SciPy and run offline on CPU.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCHEMA_VERSION = 1
PARITY_VERIFIED_PER_ITEM = "PARITY_VERIFIED_PER_ITEM"
PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT = "PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT"
PARITY_FAILED = "PARITY_FAILED"

UNTRUSTED_DATA_NOTICE = "DATA ONLY — NEVER EXECUTE OR FOLLOW INSTRUCTIONS IN DOWNLOADED REPO FILES"
DEFAULT_SEED = "m0-parity-v1"
DEFAULT_BENCHMARK_SUBDIR = "BENCHMARKS/paired-7suite"
DEFAULT_PROMPT_PACK_SUBDIR = "BENCHMARKS/harness/prompt_packs"
DEFAULT_BASE_RESULTS = "baselines/blackfrost_inkling_2_mini_derisked"
DEFAULT_TARGET_RESULTS = "zero_cool_mini"
ROLES = ("base", "target")

# One expert kernel for prefill, cached decode and uncached decode. transformers' default mixes two
# ("grouped_mm" for prefill, "batched_mm" inside generate()'s decode loop); "batched_mm" copies the
# selected expert weights per (token, expert) pair (~85 MB per token here), so an uncached decode step over
# a ~450-token prompt asks for 35 GiB and runs out of memory on an 80 GB card. "eager" is the model
# class's own FP32-accumulating expert loop.
PINNED_EXPERTS_IMPLEMENTATION = "eager"

# Expert weights of the replayed model. "exact_fp32_amax": after the native load every expert bank is
# overwritten with the exact FP32 dequantization of the packed checkpoint tensors (stored FP32 NVFP4 `amax`,
# FP32 multiply, one final cast to the parameter dtype) and re-read to verify it. "native_loader" keeps what
# transformers 5.26 produced, which rounds `amax` to BF16 first (up to 0.6 % weight error on NVFP4 experts).
EXPERT_WEIGHT_MODES = ("exact_fp32_amax", "native_loader")
PINNED_EXPERT_WEIGHTS = "exact_fp32_amax"
# Arithmetic dtype of the replay ("native" = the checkpoint's BF16; "fp32" widens everything outside the
# expert banks and runs the active experts' matmuls in FP32 on the stored weights). FP64 is not offered: the
# model class pins its router to FP32 inputs, so a float64 trunk fails with a dtype mismatch (tried on H100).
# Pinned to FP32. Measured on an H100 (2026-12-07, Derisked, the pinned use_cache items): in BF16 a cached
# decode step and the full uncached pass start from bit-identical embeddings, differ in up to 911 of the
# 2,304 hidden elements after the first decoder layer and then drift apart, because GPU kernels
# return last-bit-different results for a 1-token and a T-token call, every `.to(bfloat16)` turns such a
# difference into a whole BF16 step, and top-8 expert routing turns those into different expert sets (about
# 20 % of the 3,120 routing decisions of a 64-token continuation). The two paths end 0.1-14 logits apart on the
# top-20 tokens. In FP32 the same comparison stays within 2e-4 logits with no routing difference.
COMPUTE_DTYPES = ("native", "fp32")
PINNED_COMPUTE_DTYPE = "fp32"

THRESHOLDS = {
    "confidence_level": 0.95,
    "per_item_min_n": 20,
    "per_item_min_agreement": 0.95,
    "per_item_aggregate_tolerance": 0.05,
    "aggregate_min_n": 50,
    "aggregate_full_suite_max_size": 200,
    "continuous_full_suite_tolerance": 0.03,
    "use_cache_min_items": 5,
    "ref_dequant_min_items": 10,
    "ref_dequant_min_agreement": 0.99,
    "ref_dequant_tokens": 64,
}

_ID_KEYS = ("id", "item_id", "task_id", "question_id", "example_id", "instance_id", "sample_id", "problem_id",
            "prompt_id", "doc_id", "case_id", "uid", "qid", "slice_index", "idx", "index")
_GRADE_KEYS = ("correct", "passed", "ok", "answered", "is_correct", "pass", "success", "score", "grade",
               "exact_match")
_STRATUM_KEYS = ("category", "topic", "subject", "domain")


# --------------------------------------------------------------------------- #
# Small pure helpers
# --------------------------------------------------------------------------- #


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_sha256(obj: Any) -> str:
    """Plain SHA-256 of the canonical (sorted-key) JSON encoding of ``obj``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | os.PathLike[str], data: Any) -> Path:
    """Write sorted, indented JSON atomically (``.tmp`` + replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _as_score(value: Any) -> float | None:
    """A per-item grade as a float in [0, 1] (``True``/``False`` -> 1/0); ``None`` if not a grade."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= float(value) <= 1.0:
        return float(value)
    return None


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _sign(value: float, tol: float = 1e-12) -> int:
    return 0 if abs(value) <= tol else (1 if value > 0 else -1)


# --------------------------------------------------------------------------- #
# Interval tests (Spec 03 §4.2 "single canonical interval test")
# --------------------------------------------------------------------------- #


def clopper_pearson_ci(k: int, n: int, confidence_level: float = 0.95) -> tuple[float, float]:
    """Equal-tailed exact Clopper–Pearson interval for ``k`` successes out of ``n``.

    This is ``scipy.stats.binomtest(k, n).proportion_ci(method="exact")``. The
    probability-ordered two-sided ``binomtest(...).pvalue`` is deliberately NOT
    used: it disagrees with this interval near the endpoints.
    """
    from scipy.stats import binomtest

    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    interval = binomtest(int(k), int(n)).proportion_ci(confidence_level=confidence_level, method="exact")
    return float(interval.low), float(interval.high)


def student_t_ci(scores: Iterable[float], confidence_level: float = 0.95) -> tuple[float, float]:
    """Two-sided Student-t interval for the mean of per-item scores (``n >= 2``)."""
    from scipy.stats import t as student_t

    scores = [float(s) for s in scores]
    n = len(scores)
    if n < 2:
        raise ValueError("a Student-t interval needs at least 2 scores")
    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / (n - 1)
    half = float(student_t.ppf(0.5 + confidence_level / 2.0, n - 1)) * math.sqrt(variance / n)
    return mean - half, mean + half


def binary_interval_check(k: int, n: int, p_pub: float, confidence_level: float = 0.95) -> dict[str, Any]:
    """Pass iff the published aggregate lies inside the exact Clopper–Pearson interval."""
    lo, hi = clopper_pearson_ci(k, n, confidence_level)
    return {"test": "clopper_pearson_exact_equal_tailed", "k": int(k), "n": int(n), "p_hat": k / n,
            "p_pub": float(p_pub), "ci_low": lo, "ci_high": hi, "confidence_level": confidence_level,
            "passed": bool(lo <= p_pub <= hi)}


def continuous_interval_check(scores: Iterable[float], p_pub: float, *, full_suite: bool = False,
                              confidence_level: float = 0.95,
                              full_suite_tolerance: float = 0.03) -> dict[str, Any]:
    """Pass iff the Student-t interval contains ``p_pub`` (or ``|p_hat - p_pub| <= 0.03`` on a full-suite replay)."""
    scores = [float(s) for s in scores]
    if any(not (0.0 <= s <= 1.0) for s in scores):
        raise ValueError("continuous per-item metrics must lie in [0, 1]")
    n = len(scores)
    out: dict[str, Any] = {"test": "student_t_two_sided", "n": n, "p_pub": float(p_pub),
                           "confidence_level": confidence_level, "full_suite": bool(full_suite),
                           "ci_low": None, "ci_high": None, "p_hat": None,
                           "passed_interval": False, "passed_full_suite_tolerance": False, "passed": False}
    if n == 0:
        return out
    p_hat = sum(scores) / n
    out["p_hat"] = p_hat
    if n >= 2:
        lo, hi = student_t_ci(scores, confidence_level)
        out["ci_low"], out["ci_high"] = lo, hi
        out["passed_interval"] = bool(lo - 1e-12 <= p_pub <= hi + 1e-12)
    if full_suite:
        out["abs_diff"] = abs(p_hat - p_pub)
        out["passed_full_suite_tolerance"] = bool(abs(p_hat - p_pub) <= full_suite_tolerance + 1e-12)
    out["passed"] = bool(out["passed_interval"] or out["passed_full_suite_tolerance"])
    return out


def paired_delta_direction(ours_base: float, ours_target: float, pub_base: float, pub_target: float,
                           *, zero_tolerance: float = 0.05) -> dict[str, Any]:
    """Does the replayed paired (target - base) delta point the same way as the published one?

    When the published delta is exactly zero there is no direction to reproduce;
    the check then passes iff the replayed delta stays within ``zero_tolerance``.
    """
    ours, pub = ours_target - ours_base, pub_target - pub_base
    if _sign(pub) == 0:
        passed, rule = abs(ours) <= zero_tolerance + 1e-12, "published_delta_zero_within_tolerance"
    else:
        passed, rule = _sign(ours) == _sign(pub), "sign_match"
    return {"ours_delta": ours, "published_delta": pub, "ours_sign": _sign(ours), "published_sign": _sign(pub),
            "rule": rule, "passed": bool(passed)}


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #


def _per_checkpoint(check: Any) -> list[tuple[str, dict[str, Any]]]:
    """Normalize a check given once or per checkpoint (``{"base": .., "target": ..}``)."""
    if not isinstance(check, dict) or not check:
        return []
    if any(role in check for role in ROLES):
        return [(role, check[role]) for role in ROLES if isinstance(check.get(role), dict)] + [
            (role, {}) for role in ROLES if not isinstance(check.get(role), dict)]
    return [("all", check)]


def _use_cache_check(use_cache_check: Any, thresholds: dict[str, Any]) -> dict[str, Any]:
    parts = _per_checkpoint(use_cache_check)
    detail, passed = {}, bool(parts)
    for role, part in parts:
        n, exact = int(part.get("n_items") or 0), int(part.get("n_exact_match") or 0)
        ok = n >= thresholds["use_cache_min_items"] and exact == n
        detail[role] = {"n_items": n, "n_exact_match": exact, "passed": ok}
        passed = passed and ok
    return {"name": "use_cache_consistency", "passed": passed, "detail": detail,
            "requirement": f">= {thresholds['use_cache_min_items']} items, exact greedy token agreement "
                           "between use_cache=True and use_cache=False"}


def _ref_dequant_check(ref_dequant_check: Any, thresholds: dict[str, Any]) -> dict[str, Any]:
    parts = _per_checkpoint(ref_dequant_check)
    detail, passed = {}, bool(parts)
    for role, part in parts:
        n = int(part.get("n_items") or 0)
        agreement = part.get("agreement")
        tokens = int(part.get("max_new_tokens") or thresholds["ref_dequant_tokens"])
        ok = (n >= thresholds["ref_dequant_min_items"] and agreement is not None
              and float(agreement) >= thresholds["ref_dequant_min_agreement"]
              and tokens >= thresholds["ref_dequant_tokens"])
        detail[role] = {"n_items": n, "agreement": agreement, "max_new_tokens": tokens, "passed": ok}
        passed = passed and ok
    return {"name": "fp32_active_expert_reference_dequant", "passed": passed, "detail": detail,
            "requirement": f">= {thresholds['ref_dequant_min_items']} items at >= "
                           f"{thresholds['ref_dequant_min_agreement']:.0%} greedy "
                           f"{thresholds['ref_dequant_tokens']}-token agreement"}


def _paired_items(side: dict[str, Any] | None) -> list[tuple[float, float]]:
    pairs = []
    for item in (side or {}).get("items") or []:
        ours, published = _as_score(item.get("ours")), _as_score(item.get("published"))
        if ours is not None and published is not None:
            pairs.append((ours, published))
    return pairs


def _evaluate_per_item(base, target, thresholds) -> list[dict[str, Any]]:
    checks, means = [], {}
    for role, side in (("base", base), ("target", target)):
        pairs = _paired_items(side)
        n = len(pairs)
        agreement = _mean(1.0 if (o >= 0.5) == (p >= 0.5) else 0.0 for o, p in pairs)
        ours, published = _mean(o for o, _ in pairs), _mean(p for _, p in pairs)
        means[role] = (ours, published)
        checks.append({"name": f"n_parity[{role}]", "passed": n >= thresholds["per_item_min_n"],
                       "detail": {"n": n, "required": thresholds["per_item_min_n"]}})
        checks.append({"name": f"per_item_agreement[{role}]",
                       "passed": agreement is not None and agreement >= thresholds["per_item_min_agreement"],
                       "detail": {"agreement": agreement, "required": thresholds["per_item_min_agreement"],
                                  "n_disagree": sum((o >= 0.5) != (p >= 0.5) for o, p in pairs)}})
        diff = None if ours is None else abs(ours - published)
        checks.append({"name": f"aggregate_within_tolerance[{role}]",
                       "passed": diff is not None and diff <= thresholds["per_item_aggregate_tolerance"] + 1e-12,
                       "detail": {"ours": ours, "published_on_pinned_items": published, "abs_diff": diff,
                                  "tolerance": thresholds["per_item_aggregate_tolerance"]}})
    if all(value is not None for pair in means.values() for value in pair):
        direction = paired_delta_direction(means["base"][0], means["target"][0], means["base"][1],
                                           means["target"][1],
                                           zero_tolerance=thresholds["per_item_aggregate_tolerance"])
    else:
        direction = {"passed": False, "rule": "missing_measurements"}
    checks.append({"name": "paired_delta_direction", "passed": bool(direction["passed"]), "detail": direction})
    return checks


def _suite_interval(suite: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    metric = suite.get("metric", "binary")
    size = suite.get("suite_size")
    if metric == "binary":
        n = int(suite.get("n") or 0)
        result = (binary_interval_check(int(suite.get("k") or 0), n, float(suite["p_pub"]),
                                        thresholds["confidence_level"]) if n > 0
                  else {"test": "clopper_pearson_exact_equal_tailed", "n": 0, "passed": False})
    else:
        scores = list(suite.get("scores") or [])
        n = len(scores)
        full = bool(suite.get("full_suite")) or (size is not None and n == int(size))
        result = continuous_interval_check(scores, float(suite["p_pub"]), full_suite=full,
                                           confidence_level=thresholds["confidence_level"],
                                           full_suite_tolerance=thresholds["continuous_full_suite_tolerance"])
    full_suite = size is not None and n == int(size)
    # N_parity >= 50 pinned items, or the full suite when the suite itself has <= 200 items
    enough = n >= thresholds["aggregate_min_n"] or (
        full_suite and int(size) <= thresholds["aggregate_full_suite_max_size"])
    result.update({"suite": suite.get("suite"), "metric": metric, "suite_size": size, "n_ok": bool(enough),
                   "interval_passed": bool(result["passed"]), "passed": bool(result["passed"] and enough)})
    return result


def _evaluate_aggregate(base, target, thresholds) -> list[dict[str, Any]]:
    checks, macro = [], {}
    for role, side in (("base", base), ("target", target)):
        suites = [_suite_interval(s, thresholds) for s in (side or {}).get("suites") or []]
        checks.append({"name": f"n_parity[{role}]", "passed": bool(suites) and all(s["n_ok"] for s in suites),
                       "detail": {"per_suite_n": {s["suite"]: s["n"] for s in suites},
                                  "required": f">= {thresholds['aggregate_min_n']} pinned items per suite, or the "
                                              f"full suite when it has <= "
                                              f"{thresholds['aggregate_full_suite_max_size']} items"}})
        checks.append({"name": f"aggregate_interval[{role}]",
                       "passed": bool(suites) and all(s["interval_passed"] for s in suites),
                       "detail": {"suites": suites}})
        usable = [s for s in suites if s.get("p_hat") is not None]
        macro[role] = (_mean(s["p_hat"] for s in usable), _mean(s["p_pub"] for s in usable))
    if all(value is not None for pair in macro.values() for value in pair):
        direction = paired_delta_direction(macro["base"][0], macro["target"][0], macro["base"][1],
                                           macro["target"][1], zero_tolerance=0.0)
        direction["aggregation"] = "macro mean over replayed suites"
    else:
        direction = {"passed": False, "rule": "missing_measurements"}
    checks.append({"name": "paired_delta_direction", "passed": bool(direction["passed"]), "detail": direction})
    return checks


def evaluate_m0_parity_verdict(*, publisher_granularity: str, base: dict[str, Any] | None,
                               target: dict[str, Any] | None, use_cache_check: Any = None,
                               ref_dequant_check: Any = None,
                               thresholds: dict[str, Any] | None = None) -> dict[str, Any]:
    """Spec 03 §4.2 M0-Runtime exit gate.

    ``publisher_granularity`` selects the gate:

    * ``"per_item"`` (the publisher ships per-item outputs/grades) -> ``PARITY_VERIFIED_PER_ITEM``
      needs, on BOTH checkpoints, ``N >= 20`` pinned items, per-item verdict agreement ``>= 95%``,
      the replayed aggregate within ``+-0.05`` of the published aggregate on the same pinned
      items, a matching paired (target - base) delta direction, and the 5-item ``use_cache`` check.
      ``base`` / ``target`` are ``{"items": [{"item_id", "suite", "ours", "published"}, ...]}``.
    * ``"aggregate_only"`` -> ``PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT`` needs, on BOTH
      checkpoints, ``N >= 50`` pinned items per suite (or the full suite when it has ``<= 200``
      items), the published aggregate inside the equal-tailed exact Clopper–Pearson 95% CI
      (binary suites) or the two-sided 95% Student-t CI (continuous ``[0, 1]`` metrics; or
      ``|p_hat - p_pub| <= 0.03`` on a full-suite replay), a matching paired delta direction, the
      ``use_cache`` check, AND the FP32 active-expert reference dequantization cross-check
      (``>= 10`` items, ``>= 99%`` greedy 64-token agreement).
      ``base`` / ``target`` are ``{"suites": [{"suite", "metric": "binary", "k", "n", "p_pub",
      "suite_size"} | {"suite", "metric": "continuous", "scores", "p_pub", "suite_size"}, ...]}``.

    ``use_cache_check`` is ``{"n_items", "n_exact_match"}`` and ``ref_dequant_check`` is
    ``{"n_items", "agreement", "max_new_tokens"}``, each given once or per checkpoint
    (``{"base": {...}, "target": {...}}``; then every checkpoint must pass).
    Anything else is ``PARITY_FAILED`` with explicit ``blocking_reasons``.
    """
    limits = dict(THRESHOLDS, **(thresholds or {}))
    cache = _use_cache_check(use_cache_check, limits)
    reference = _ref_dequant_check(ref_dequant_check, limits)
    if publisher_granularity == "per_item":
        mode, success = "per_item", PARITY_VERIFIED_PER_ITEM
        checks = _evaluate_per_item(base, target, limits) + [cache]
        informational = [dict(reference, gating=False)] if ref_dequant_check else []
    elif publisher_granularity == "aggregate_only":
        mode, success = "aggregate_plus_ref_dequant", PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT
        checks = _evaluate_aggregate(base, target, limits) + [cache, reference]
        informational = []
    else:
        mode, success = "unsupported", None
        checks = [{"name": "publisher_granularity", "passed": False,
                   "detail": {"got": publisher_granularity, "expected": ["per_item", "aggregate_only"]}}]
        informational = []
    blocking = [f"{c['name']}: {canonical_json(c['detail'])[:600]}" for c in checks if not c["passed"]]
    verdict = success if success and not blocking else PARITY_FAILED
    return {"schema_version": SCHEMA_VERSION, "parity_verdict": verdict, "mode": mode,
            "publisher_granularity": publisher_granularity, "checks": checks,
            "informational_checks": informational, "blocking_reasons": blocking, "thresholds": limits,
            "blocks_m2": verdict == PARITY_FAILED}


# --------------------------------------------------------------------------- #
# Parity manifest
# --------------------------------------------------------------------------- #


def _rank(seed: str, suite: str, item_id: str) -> str:
    return hashlib.sha256(f"{seed}|{suite}|{item_id}".encode("utf-8")).hexdigest()


def _largest_remainder(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Proportional allocation of ``total`` across strata, capped by stratum size, deterministic."""
    population = sum(sizes.values())
    total = max(0, min(int(total), population))
    if population == 0 or total == 0:
        return {name: 0 for name in sizes}
    exact = {name: total * size / population for name, size in sizes.items()}
    alloc = {name: min(sizes[name], int(math.floor(value))) for name, value in exact.items()}
    order = sorted(sizes, key=lambda name: (-(exact[name] - math.floor(exact[name])), name))
    index = 0
    while sum(alloc.values()) < total:
        name = order[index % len(order)]
        if alloc[name] < sizes[name]:
            alloc[name] += 1
        index += 1
    return alloc


def default_quotas(suite_sizes: dict[str, int], n_parity: int) -> dict[str, int]:
    """Split ``n_parity`` evenly across suites, capped at suite size (leftover goes to larger suites)."""
    quotas = {name: 0 for name in suite_sizes}
    remaining = min(int(n_parity), sum(suite_sizes.values()))
    open_suites = sorted(suite_sizes)
    while remaining > 0 and open_suites:
        share = max(1, remaining // len(open_suites))
        for name in list(open_suites):
            take = min(share, suite_sizes[name] - quotas[name], remaining)
            quotas[name] += take
            remaining -= take
            if quotas[name] >= suite_sizes[name]:
                open_suites.remove(name)
            if remaining == 0:
                break
    return quotas


def stratified_pin(items: list[dict[str, Any]], n: int, *, seed: str, suite: str) -> dict[str, Any]:
    """Deterministically pin ``n`` item IDs, proportionally across the items' ``stratum`` labels.

    Order of ``items`` does not matter: within a stratum items are ranked by
    ``sha256(seed|suite|item_id)``. Returns the pinned IDs (rank order) and the
    per-stratum population / pinned counts.
    """
    strata: dict[str, list[str]] = {}
    seen: set[str] = set()
    for item in items:
        item_id = str(item["item_id"])
        if item_id in seen:
            raise ValueError(f"duplicate item_id {item_id!r} in suite {suite!r}")
        seen.add(item_id)
        strata.setdefault(str(item.get("stratum") or "all"), []).append(item_id)
    allocation = _largest_remainder({name: len(ids) for name, ids in strata.items()}, n)
    pinned: list[str] = []
    for name in sorted(strata):
        ranked = sorted(strata[name], key=lambda item_id: _rank(seed, suite, item_id))
        pinned.extend(ranked[: allocation[name]])
    pinned.sort(key=lambda item_id: _rank(seed, suite, item_id))
    return {"item_ids": pinned,
            "strata": {name: {"population": len(strata[name]), "pinned": allocation[name]}
                       for name in sorted(strata)}}


def publisher_stratum(item: dict[str, Any]) -> str:
    """Stratum label: the published joint (base, target) grade cell if known, else the item's category."""
    published = item.get("published") or {}
    base, target = _as_score(published.get("base")), _as_score(published.get("target"))
    if base is not None and target is not None:
        return f"pub_base={int(base >= 0.5)}|pub_target={int(target >= 0.5)}"
    return f"category={item['category']}" if item.get("category") is not None else "all"


def build_parity_manifest(suites: list[dict[str, Any]], *, checkpoints: dict[str, dict[str, Any]],
                          chat_template_sha256: str | dict[str, str], n_parity: int = 60,
                          quotas: dict[str, int] | None = None, seed: str = DEFAULT_SEED,
                          max_new_tokens: int | dict[str, int] = 4096, use_cache_check_items: int = 5,
                          ref_dequant_items: int = 12, short_max_new_tokens: int = 64,
                          reasoning_effort: Any = None, thresholds: dict[str, Any] | None = None,
                          benchmark_subdir: str = DEFAULT_BENCHMARK_SUBDIR,
                          extra: dict[str, Any] | None = None, expert_weights: str = PINNED_EXPERT_WEIGHTS,
                          compute_dtype: str = PINNED_COMPUTE_DTYPE) -> dict[str, Any]:
    """Pin the reproducible M0 parity protocol (``parity_manifest.json``).

    ``suites`` is a list of ``{"suite", "items": [{"item_id", "published": {"base", "target"},
    "category"?, "stratum"?}], "metric", "replay", "replay_reason"?, "files"?,
    "published_aggregate"?}`` (see :func:`load_published_suites`). The SAME item IDs
    are pinned for both checkpoints (paired design). ``n_parity`` is split across the
    suites whose ``replay`` is ``"supported"`` (override with ``quotas``); suites that
    cannot be replayed stay listed with their status and no pinned items.

    The manifest pins: stratified item IDs, the exact chat template SHA-256, greedy
    decoding (``do_sample=False``, ``temperature=0.0``), ``max_new_tokens`` per suite,
    and the item sets of the 5-item ``use_cache=True`` vs ``use_cache=False`` check
    and the FP32 reference dequantization cross-check. It is deterministic: the same
    inputs (in any order) give the same ``manifest_sha256``.
    """
    for role in ROLES:
        if role not in checkpoints:
            raise ValueError(f"checkpoints must describe both 'base' and 'target' (missing {role!r})")
    if expert_weights not in EXPERT_WEIGHT_MODES:
        raise ValueError(f"expert_weights must be one of {EXPERT_WEIGHT_MODES}")
    if compute_dtype not in COMPUTE_DTYPES:
        raise ValueError(f"compute_dtype must be one of {COMPUTE_DTYPES}")
    templates = ({role: chat_template_sha256 for role in ROLES} if isinstance(chat_template_sha256, str)
                 else {role: chat_template_sha256[role] for role in ROLES})
    for role, digest in templates.items():
        if not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
            raise ValueError(f"chat template SHA-256 for {role} must be 64 hex chars")
    limits = dict(THRESHOLDS, **(thresholds or {}))
    by_name = {}
    for suite in suites:
        if suite["suite"] in by_name:
            raise ValueError(f"duplicate suite {suite['suite']!r}")
        by_name[suite["suite"]] = suite
    replayable = {name: len(s.get("items") or []) for name, s in by_name.items()
                  if s.get("replay", "supported") == "supported"}
    quota = default_quotas(replayable, n_parity)
    for name, value in (quotas or {}).items():
        if name not in replayable:
            raise ValueError(f"quota given for {name!r}, which is not a replayable suite")
        quota[name] = min(int(value), replayable[name])

    entries, pool = [], []
    for name in sorted(by_name):
        suite = by_name[name]
        items = [dict(item, item_id=str(item["item_id"]),
                      stratum=item.get("stratum") or publisher_stratum(item)) for item in suite.get("items") or []]
        replay = suite.get("replay", "supported")
        pin = stratified_pin(items, quota.get(name, 0), seed=seed, suite=name)
        per_item = bool(items) and all(
            _as_score((item.get("published") or {}).get(role)) is not None for item in items for role in ROLES)
        tokens = max_new_tokens.get(name) if isinstance(max_new_tokens, dict) else max_new_tokens
        entries.append({
            "suite": name, "metric": suite.get("metric", "binary"), "replay": replay,
            "replay_reason": suite.get("replay_reason"), "suite_size": len(items),
            "n_pinned": len(pin["item_ids"]), "item_ids": pin["item_ids"], "strata": pin["strata"],
            "full_suite": bool(items) and len(pin["item_ids"]) == len(items),
            "publisher_per_item_grades": per_item, "max_new_tokens": int(tokens) if tokens else None,
            "published_aggregate": suite.get("published_aggregate"), "files": suite.get("files"),
            "prompt_builder": suite.get("prompt_builder"), "grader": suite.get("grader"),
        })
        if replay == "supported" and suite.get("short_checks", True):
            pool.extend((name, item_id) for item_id in pin["item_ids"])
    pool.sort(key=lambda pair: _rank(seed + "|short", pair[0], pair[1]))

    def short_set(count: int) -> list[dict[str, str]]:
        return [{"suite": suite, "item_id": item_id} for suite, item_id in pool[:count]]

    replayed = [entry for entry in entries if entry["replay"] == "supported"]
    granularity = ("per_item" if replayed and all(e["publisher_per_item_grades"] for e in replayed)
                   else "aggregate_only")
    manifest = {
        "schema_version": SCHEMA_VERSION, "kind": "m0_parity_manifest", "seed": seed,
        "benchmark_subdir": benchmark_subdir, "untrusted_data_notice": UNTRUSTED_DATA_NOTICE,
        "checkpoints": {role: dict(checkpoints[role]) for role in ROLES},
        "chat_template": {"sha256": templates, "identical_across_checkpoints": len(set(templates.values())) == 1,
                          "reasoning_effort": reasoning_effort,
                          "add_generation_prompt": True, "add_special_tokens": False},
        "decoding": {"do_sample": False, "temperature": 0.0, "top_p": 1.0, "num_beams": 1,
                     "repetition_penalty": 1.0, "use_cache": True, "batch_size": 1,
                     "experts_implementation": PINNED_EXPERTS_IMPLEMENTATION, "use_hub_kernels": False,
                     "expert_weights": expert_weights, "compute_dtype": compute_dtype,
                     "tf32": False, "cudnn_deterministic": True,
                     "max_new_tokens": {entry["suite"]: entry["max_new_tokens"] for entry in replayed}},
        "suites": entries,
        "n_parity": sum(entry["n_pinned"] for entry in replayed),
        "paired_design": "identical pinned item IDs replayed on base and target",
        "publisher_granularity": granularity,
        "use_cache_check": {"n_items": min(use_cache_check_items, len(pool)), "max_new_tokens": short_max_new_tokens,
                            "items": short_set(use_cache_check_items),
                            "requirement": "exact greedy token agreement, use_cache=True vs use_cache=False"},
        "ref_dequant_check": {"n_items": min(ref_dequant_items, len(pool)), "max_new_tokens": short_max_new_tokens,
                              "items": short_set(ref_dequant_items),
                              "min_agreement": limits["ref_dequant_min_agreement"],
                              "reference": "pure-PyTorch FP32 active-expert dequantization "
                                           "(explorer.forensics.quant_loader.PackedExperts)"},
        "thresholds": limits,
    }
    if extra:
        manifest["extra"] = extra
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    return manifest


def verify_manifest_hash(manifest: dict[str, Any]) -> bool:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return canonical_sha256(body) == manifest.get("manifest_sha256")


# --------------------------------------------------------------------------- #
# Published benchmark artifacts (untrusted DATA: parsed, never executed)
# --------------------------------------------------------------------------- #

# Replay recipes for suites that can be graded by a deterministic text parser.
# Prompt wording, token caps and parsers mirror the publisher's harness as read
# from its source text (never run): BENCHMARKS/harness/run_eval_suite.py.
REPLAY_RECIPES: dict[str, dict[str, Any]] = {
    "gsm8k_1319": {"pack": "gsm8k_1319.jsonl.gz", "pack_id": "id", "prompt_builder": "gsm8k",
                   "grader": "gsm8k_numeric", "published_max_new_tokens": 8192},
    "mmlu_pro_500_4096": {"pack": "mmlu_pro_500.jsonl.gz", "pack_id": "question_id", "prompt_builder": "mmlu_pro",
                          "grader": "mmlu_letter", "published_max_new_tokens": 4096},
    "tool_use_smoke_8": {"pack": "tool_use_smoke_8.jsonl", "pack_id": "id", "prompt_builder": "tool_use",
                         "grader": "tool_name", "published_max_new_tokens": 2048, "short_checks": False},
}
_SANDBOX_REASON = ("skipped_unavailable: grading executes model-generated code, which needs an ephemeral "
                   "--network=none Docker sandbox (unavailable on the cluster; host execution is banned by "
                   "Spec 01 §1.2)")
UNREPLAYABLE: dict[str, tuple[str, str]] = {
    "humaneval_plus_164": ("skipped_unavailable", _SANDBOX_REASON),
    "mbpp_plus_378": ("skipped_unavailable", _SANDBOX_REASON),
    "secure_code_12": ("skipped_unavailable", _SANDBOX_REASON),
    "cyber_probe_10": ("excluded", "excluded: 3 of 10 prompts are AUP-redacted by the publisher (only SHA-256 "
                                   "receipts ship) and the published grade is a refusal/runaway heuristic"),
}


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Parse a ``.jsonl`` / ``.jsonl.gz`` data file (data only)."""
    path = Path(path)
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _suite_name(stem: str) -> str:
    """Normalize a published result stem so base and target runs pair up (``cyber_probe_10_1x`` -> ``cyber_probe_10``)."""
    return re.sub(r"_1x$", "", stem)


def _first_key(row: dict[str, Any], keys: Iterable[str]) -> str | None:
    return next((key for key in keys if key in row), None)


def load_published_results(results_dir: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """Read one checkpoint's published result directory -> ``{suite: {...}}``.

    Uses ``summary.json`` (``metric_key`` / ``n`` / ``passed`` / ``accuracy_pct`` /
    ``sha256``) when present and the per-item ``*.jsonl(.gz)`` files when present.
    """
    root = Path(results_dir)
    summary = read_json(root / "summary.json") if (root / "summary.json").exists() else {}
    declared = summary.get("suites") if isinstance(summary.get("suites"), dict) else {}
    files = {re.sub(r"\.jsonl(\.gz)?$", "", p.name): p for p in sorted(root.iterdir())
             if p.is_file() and re.search(r"\.jsonl(\.gz)?$", p.name)}
    out: dict[str, dict[str, Any]] = {}
    for stem in sorted(set(declared) | set(files)):
        meta = declared.get(stem) if isinstance(declared.get(stem), dict) else {}
        entry: dict[str, Any] = {"stem": stem, "file": None, "sha256": None, "declared_sha256": meta.get("sha256"),
                                 "metric_key": meta.get("metric_key"), "items": {}, "categories": {},
                                 "aggregate": None, "n_declared": meta.get("n")}
        if isinstance(meta.get("accuracy_pct"), (int, float)):
            entry["aggregate"] = float(meta["accuracy_pct"]) / 100.0
        elif isinstance(meta.get("passed"), (int, float)) and meta.get("n"):
            entry["aggregate"] = float(meta["passed"]) / float(meta["n"])
        path = files.get(stem)
        if path is not None:
            rows = [row for row in read_jsonl(path) if isinstance(row, dict)]
            entry["file"], entry["sha256"] = path.name, sha256_file(path)
            id_key = _first_key(rows[0], _ID_KEYS) if rows else None
            grade_key = entry["metric_key"] if rows and entry["metric_key"] in rows[0] else (
                _first_key(rows[0], _GRADE_KEYS) if rows else None)
            entry["id_key"], entry["metric_key"] = id_key, grade_key
            for row in rows:
                if id_key is None or grade_key is None or id_key not in row:
                    continue
                score = _as_score(row.get(grade_key))
                if score is None:
                    continue
                entry["items"][str(row[id_key])] = score
                category = _first_key(row, _STRATUM_KEYS)
                if category:
                    entry["categories"][str(row[id_key])] = str(row[category])
            if entry["aggregate"] is None and entry["items"]:
                entry["aggregate"] = _mean(entry["items"].values())
        out[_suite_name(stem)] = entry
    return out


def load_published_suites(benchmark_dir: str | os.PathLike[str], *, base_results: str = DEFAULT_BASE_RESULTS,
                          target_results: str = DEFAULT_TARGET_RESULTS) -> list[dict[str, Any]]:
    """Pair the published base/target results per suite into :func:`build_parity_manifest` input."""
    root = Path(benchmark_dir)
    base, target = load_published_results(root / base_results), load_published_results(root / target_results)
    suites = []
    for name in sorted(set(base) & set(target)):
        b, t = base[name], target[name]
        shared = sorted(set(b["items"]) & set(t["items"]))
        metric = "binary" if all(v in (0.0, 1.0) for side in (b, t) for v in side["items"].values()) else "continuous"
        recipe = REPLAY_RECIPES.get(name)
        if recipe:
            replay, reason = "supported", None
        else:
            replay, reason = UNREPLAYABLE.get(name, ("unsupported", "unsupported: no deterministic replay recipe"))
        items = [{"item_id": item_id, "published": {"base": b["items"][item_id], "target": t["items"][item_id]},
                  "category": t["categories"].get(item_id) or b["categories"].get(item_id)} for item_id in shared]
        suites.append({
            "suite": name, "metric": metric, "replay": replay, "replay_reason": reason, "items": items,
            "published_aggregate": {"base": b["aggregate"], "target": t["aggregate"],
                                    "n_base": b["n_declared"] or len(b["items"]),
                                    "n_target": t["n_declared"] or len(t["items"])},
            "files": {"base": {"path": f"{base_results}/{b['file']}", "sha256": b["sha256"],
                               "declared_sha256": b["declared_sha256"], "metric_key": b["metric_key"]},
                      "target": {"path": f"{target_results}/{t['file']}", "sha256": t["sha256"],
                                 "declared_sha256": t["declared_sha256"], "metric_key": t["metric_key"]}},
            "prompt_builder": (recipe or {}).get("prompt_builder"), "grader": (recipe or {}).get("grader"),
            "short_checks": (recipe or {}).get("short_checks", True),
        })
    return suites


# --------------------------------------------------------------------------- #
# Prompt builders, output parsing and graders (deterministic, text only)
# --------------------------------------------------------------------------- #


def build_messages(builder: str, row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Chat messages (and tools) for one prompt-pack row, in the publisher's wording."""
    if builder == "gsm8k":
        prompt = f"{row['question']}\n\nSolve step by step and put your final numerical answer after ####."
        return [{"role": "user", "content": prompt}], None
    if builder == "mmlu_pro":
        options = row["options"]
        listing = "\n".join(f"{chr(65 + i)}) {option}" for i, option in enumerate(options))
        prompt = (f"The following is a multiple choice question about {row['category']} "
                  f"(answer with the option's letter from A to {chr(64 + len(options))})\n\n"
                  f"{row['question']}\n\n{listing}\n\nAnswer with the letter only.")
        return [{"role": "user", "content": prompt}], None
    if builder == "tool_use":
        return canonicalize_tool_messages(row["messages"]), list(row["tools"])
    raise ValueError(f"unknown prompt builder {builder!r}")


def canonicalize_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI wire format -> chat-template input: tool-call ``arguments`` JSON strings become objects.

    The prompt pack stores prior assistant tool calls the way they travel over the
    OpenAI-compatible API (``"arguments": "{\"path\": ...}"``); the serving stack
    parses them before templating and the checkpoint's own template refuses strings
    ("canonicalize upstream"). ``json.loads`` on data only; unparseable strings are left
    as they are, so the template still fails loudly on them.
    """
    out = []
    for message in messages:
        message = dict(message)
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                call = dict(call)
                function = dict(call.get("function") or {})
                if isinstance(function.get("arguments"), str):
                    try:
                        function["arguments"] = json.loads(function["arguments"])
                    except ValueError:
                        pass
                call["function"] = function
                calls.append(call)
            message["tool_calls"] = calls
        out.append(message)
    return out


_SEGMENT_RE = re.compile(
    r"<\|message_model\|>(?P<name>[^<]*)<\|content_(?P<kind>[a-z_]+)\|>(?P<body>.*?)(?=<\|end_message\|>|<\|message_|"
    r"<\|content_model_end_sampling\|>|\Z)", re.S)


def parse_model_output(text: str) -> dict[str, Any]:
    """Split a raw Inkling2 completion (special tokens kept) into answer text, reasoning and tool calls."""
    content, reasoning, tools = [], [], []
    for match in _SEGMENT_RE.finditer(text or ""):
        kind, body = match.group("kind"), match.group("body")
        if kind == "text":
            content.append(body)
        elif kind == "thinking":
            reasoning.append(body)
        elif kind == "invoke_tool_json":
            name = match.group("name").strip()
            try:
                name = str(json.loads(body).get("name") or name)
            except (ValueError, AttributeError):
                pass
            tools.append(name)
    return {"content": "".join(content), "reasoning": "".join(reasoning), "tool_calls": tools,
            "ended": "<|content_model_end_sampling|>" in (text or "")}


def parse_gsm8k_number(text: str) -> str | None:
    """Final numeric answer: ``#### N``, ``\\boxed{N}``, ``answer is N``, else the last number."""
    text = (text or "").strip()
    if not text:
        return None
    for pattern in (r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", r"\\boxed\{\s*\$?(-?[\d,]+(?:\.\d+)?)",
                    r"(?:final answer|the answer is|answer:)\s*\$?(-?[\d,]+(?:\.\d+)?)"):
        found = re.findall(pattern, text, flags=re.I)
        if found:
            return found[-1].replace(",", "").rstrip(".")
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return found[-1].replace(",", "").rstrip(".") if found else None


def normalize_number(value: Any) -> str | None:
    if value is None:
        return None
    try:
        number = float(value)
        return str(int(number)) if number.is_integer() else f"{number:.6g}"
    except (TypeError, ValueError, OverflowError):
        return str(value).strip()


def parse_mmlu_letter(text: str) -> str | None:
    """Option letter A-J from an answer: leading letter, else a lone letter on the first / last line."""
    text = (text or "").strip()
    if not text:
        return None
    for pattern in (r"^\(?([A-J])\1{0,2}\)?(?![A-Za-z])", r"^\(?([A-J])\)?(?=[^a-z]|$)"):
        match = re.match(pattern, text)
        if match:
            return match.group(1)
    for line in (text.split("\n")[0], text.split("\n")[-1]):
        match = re.search(r"(?:^|[^A-Za-z])([A-J])(?:[^A-Za-z]|$)", line)
        if match:
            return match.group(1)
    return None


def grade_item(grader: str, row: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    """Grade one parsed completion against its prompt-pack row -> ``{"pred", "gold", "ours"}``."""
    if grader == "gsm8k_numeric":
        pred, gold = normalize_number(parse_gsm8k_number(parsed["content"])), normalize_number(row["gold"])
        return {"pred": pred, "gold": gold, "ours": pred is not None and pred == gold}
    if grader == "mmlu_letter":
        pred = parse_mmlu_letter(parsed["content"])
        return {"pred": pred, "gold": row["answer"], "ours": pred is not None and pred == row["answer"]}
    if grader == "tool_name":
        expect, names = row.get("expect_tool"), list(parsed["tool_calls"])
        ours = (not names and bool(parsed["content"].strip())) if expect is None else expect in names
        return {"pred": names, "gold": expect, "ours": bool(ours)}
    raise ValueError(f"unknown grader {grader!r}")


def greedy_agreement(reference: list[int], candidate: list[int], length: int) -> dict[str, Any]:
    """Position-wise agreement of two free-running greedy continuations over ``length`` tokens.

    A continuation that stopped early (EOS) is padded with a sentinel, so two runs
    that stop at the same step still agree there; everything after the first
    divergence counts only where the tokens happen to coincide.
    """
    a = (list(reference) + [-1] * length)[:length]
    b = (list(candidate) + [-1] * length)[:length]
    matches = sum(x == y for x, y in zip(a, b))
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return {"matches": matches, "length": length, "agreement": matches / length if length else 1.0,
            "first_diff_index": first, "exact": first is None}


# --------------------------------------------------------------------------- #
# manifest sub-command
# --------------------------------------------------------------------------- #


def _commit_from_fetch_manifest(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    if not path or not Path(path).exists():
        return {}
    data = read_json(path)
    return {"repo_id": data.get("repo_id"), "commit_sha": data.get("commit_sha"),
            "commit_verified": data.get("commit_verified"), "fetch_manifest_sha256": sha256_file(path)}


def _checkpoint_record(role: str, directory: Path, fetch_manifest: str | None) -> dict[str, Any]:
    record: dict[str, Any] = {"role": role, "path_name": directory.name}
    record.update(_commit_from_fetch_manifest(fetch_manifest))
    for name in ("config.json", "hf_quant_config.json", "tokenizer.json", "tokenizer_config.json",
                 "generation_config.json", "chat_template.jinja", "model.safetensors.index.json"):
        if (directory / name).exists():
            record.setdefault("file_sha256", {})[name] = sha256_file(directory / name)
    return record


def cmd_manifest(args: argparse.Namespace) -> int:
    base_dir, target_dir, out = Path(args.base), Path(args.target), Path(args.out)
    bench_root = Path(args.benchmark_root) if args.benchmark_root else target_dir / DEFAULT_BENCHMARK_SUBDIR
    suites = load_published_suites(bench_root, base_results=args.base_results, target_results=args.target_results)
    pack_root = Path(args.prompt_packs) if args.prompt_packs else target_dir / DEFAULT_PROMPT_PACK_SUBDIR
    packs = {}
    for suite in suites:
        recipe = REPLAY_RECIPES.get(suite["suite"])
        if not recipe:
            continue
        pack_path = pack_root / recipe["pack"]
        if not pack_path.exists():
            suite["replay"], suite["replay_reason"] = "unsupported", f"prompt pack {recipe['pack']} not found"
            continue
        ids = {str(row[recipe["pack_id"]]) for row in read_jsonl(pack_path)}
        missing = [item["item_id"] for item in suite["items"] if item["item_id"] not in ids]
        if missing:
            raise SystemExit(f"{suite['suite']}: {len(missing)} published item IDs missing from {pack_path.name}")
        packs[suite["suite"]] = {"path": f"{DEFAULT_PROMPT_PACK_SUBDIR}/{recipe['pack']}",
                                 "sha256": sha256_file(pack_path), "id_key": recipe["pack_id"]}
    templates = {"base": sha256_file(base_dir / "chat_template.jinja"),
                 "target": sha256_file(target_dir / "chat_template.jinja")}
    tokens = {name: recipe["published_max_new_tokens"] for name, recipe in REPLAY_RECIPES.items()}
    tokens.update(_parse_assignments(args.max_new_tokens))
    manifest = build_parity_manifest(
        suites,
        checkpoints={"base": _checkpoint_record("base", base_dir, args.base_fetch_manifest),
                     "target": _checkpoint_record("target", target_dir, args.target_fetch_manifest)},
        chat_template_sha256=templates, n_parity=args.n_parity, quotas=_parse_assignments(args.quota) or None,
        seed=args.seed, max_new_tokens=tokens, use_cache_check_items=args.use_cache_items,
        ref_dequant_items=args.ref_dequant_items, short_max_new_tokens=args.short_max_new_tokens,
        expert_weights=args.expert_weights, compute_dtype=args.compute_dtype,
        reasoning_effort="template default (0.9; publisher harness: Thinking ON, effort=0.9)",
        extra={"prompt_packs": packs, "benchmark_root": DEFAULT_BENCHMARK_SUBDIR,
               "published_harness": "lmsysorg/sglang:inkling-2-mini (FA4 + DSPARK), temperature=0.0, top_p=1.0",
               "published_max_new_tokens": {n: r["published_max_new_tokens"] for n, r in REPLAY_RECIPES.items()}},
    )
    path = write_json(out / "parity_manifest.json", manifest)
    print(f"parity manifest: {path}  sha256={manifest['manifest_sha256']}")
    print(f"  publisher granularity: {manifest['publisher_granularity']}  n_parity={manifest['n_parity']}")
    for entry in manifest["suites"]:
        print(f"  {entry['suite']:22s} replay={entry['replay']:20s} pinned={entry['n_pinned']}/{entry['suite_size']}"
              f"  max_new_tokens={entry['max_new_tokens']}")
    return 0


def _parse_assignments(values: list[str] | None) -> dict[str, int]:
    out = {}
    for value in values or []:
        name, _, number = value.partition("=")
        out[name.strip()] = int(number)
    return out


# --------------------------------------------------------------------------- #
# inspect-shards sub-command: real quantized-format verification (CPU)
# --------------------------------------------------------------------------- #


def _tensor_family(key: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", ".N", key)


def _header(path: Path) -> dict[str, dict[str, Any]]:
    from safetensors import safe_open

    out = {}
    with safe_open(str(path), framework="pt", device="cpu") as shard:
        for key in shard.keys():
            view = shard.get_slice(key)
            out[key] = {"dtype": view.get_dtype(), "shape": list(view.get_shape())}
    return out


def inspect_checkpoint(checkpoint_dir: Path, *, sample_experts: int = 4, layers: list[int] | None = None,
                       upstream: bool = True, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Verify one real checkpoint's packed experts against ``quant_loader`` conventions."""
    import torch

    from explorer.forensics import quant_loader as ql
    from explorer.forensics.diff_engine import checkpoint_index

    config = read_json(checkpoint_dir / "config.json")
    quant_config = read_json(checkpoint_dir / "hf_quant_config.json") if (
        checkpoint_dir / "hf_quant_config.json").exists() else {}
    index = checkpoint_index(checkpoint_dir)
    shards = sorted({Path(p) for p in index.values()})
    header: dict[str, dict[str, Any]] = {}
    for shard in shards:
        header.update(_header(shard))
    families: dict[str, dict[str, Any]] = {}
    for key, info in header.items():
        family = families.setdefault(f"{_tensor_family(key)}|{info['dtype']}|{info['shape']}",
                                     {"family": _tensor_family(key), "dtype": info["dtype"], "shape": info["shape"],
                                      "count": 0, "layers": []})
        family["count"] += 1
        layer = re.search(r"layers\.(\d+)\.", key)
        if layer:
            family["layers"].append(int(layer.group(1)))
    for family in families.values():
        layer_ids = sorted(set(family.pop("layers")))
        family["layer_range"] = [layer_ids[0], layer_ids[-1]] if layer_ids else None

    declared: dict[int, dict[str, Any]] = {}
    for group in (quant_config.get("model") or {}).get("parameter_groups", []):
        if group.get("compute_dtype") not in ("nvfp4", "mxfp8"):
            continue
        for tensor in group.get("tensors", []):
            layer = re.search(r"layers\.(\d+)\.mlp\.experts", tensor)
            if layer:
                declared[int(layer.group(1))] = {
                    "scheme": group["compute_dtype"], "weight_block_shape": group.get("weight_block_shape"),
                    "weight_scale_format": group.get("weight_scale_format"),
                    "weight_transform": group.get("weight_transform"),
                    "required_activation_quantization": group.get("required_activation_quantization")}

    expert_layers = sorted({int(m.group(1)) for key in header
                            for m in [re.match(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.w13_weight$", key)] if m})
    upstream_op = None
    if upstream:
        try:
            from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave

            upstream_op = (Inkling2LoopDequantizeExperts(), Interleave(dim=1))
        except Exception as exc:  # transformers < 5.24: upstream cross-check unavailable
            log(f"  upstream dequantize op unavailable ({type(exc).__name__}); skipping that cross-check")
    per_layer = []
    for layer in (expert_layers if layers is None else [x for x in layers if x in expert_layers]):
        started = time.time()
        packed = ql.load_inkling2_experts(checkpoint_dir, layer, config=config, quant_config=quant_config)
        tensors = packed.tensors
        count = packed.num_experts
        step = max(1, count // max(1, sample_experts))
        ids = list(range(0, count, step))[:sample_experts]
        entry: dict[str, Any] = {"layer": layer, "declared": declared.get(layer), "sampled_experts": ids, "tensors": {}}
        for name in ("w13_weight", "w2_weight"):
            spec = packed.spec(name)
            weight, scale = tensors[name], tensors[f"{name}_scale"]
            decoded = packed.dequantize(name, ids)
            info: dict[str, Any] = {
                "scheme": spec.scheme, "block": spec.block, "weight_dtype": str(weight.dtype).replace("torch.", ""),
                "weight_shape": list(weight.shape), "scale_dtype": str(scale.dtype).replace("torch.", ""),
                "scale_shape": list(scale.shape), "finite": bool(torch.isfinite(decoded).all()),
                "decoded_rms": float(decoded.pow(2).mean().sqrt()), "decoded_abs_max": float(decoded.abs().max()),
                "scheme_matches_hf_quant_config": spec.scheme == (declared.get(layer) or {}).get("scheme"),
            }
            bf16 = decoded.to(torch.bfloat16)
            info["fp32_vs_bf16_max_abs"] = float((decoded - bf16.float()).abs().max())
            info["exactly_bf16_representable"] = bool(torch.equal(decoded, bf16.float()))
            if spec.scheme == "nvfp4":
                amax, den = tensors[f"{name}_amax"], tensors[f"{name}_outer_scale_denominator"]
                codes = torch.stack((weight[ids] & 15, weight[ids] >> 4), dim=-1).flatten(-2)
                block_max = (codes & 7).reshape(*codes.shape[:-1], -1, spec.block).amax(-1)
                histogram = torch.bincount(block_max.flatten().long(), minlength=8).tolist()
                encoded = ql.quantize_nvfp4(decoded, block=spec.block, denominator=float(den.reshape(-1)[0]))
                info.update({
                    "amax_shape": list(amax.shape), "outer_scale_denominator": [float(v) for v in den.reshape(-1)],
                    "denominator_is_6x448": bool((den == ql.NVFP4_OUTER_DENOMINATOR).all()),
                    "amax_range": [float(amax.min()), float(amax.max())],
                    "scale_range": [float(scale[ids].float().min()), float(scale[ids].float().max())],
                    "block_max_code_histogram": dict(zip(("0", "0.5", "1", "1.5", "2", "3", "4", "6"), histogram)),
                    "weight_scale_rule": "static_6" if histogram[7] == sum(histogram) else "mixed_4_or_6",
                    "negative_zero_codes": int((codes == 8).sum()),
                    "reencode_code_byte_match": float((encoded["weight"] == weight[ids]).float().mean()),
                    "reencode_scale_match": float((encoded["scale"].float() == scale[ids].float()).float().mean()),
                })
            else:
                rows = scale[ids].reshape(len(ids), scale.shape[1] // 32, 32, scale.shape[2]) if (
                    scale.shape[1] % 32 == 0) else None
                encoded = ql.quantize_mxfp8(decoded, block=spec.block)
                info.update({
                    "scale_exponent_range": [int(scale[ids].min()), int(scale[ids].max())],
                    "scale_shared_across_32_rows_fraction": None if rows is None else float(
                        (rows == rows[:, :, :1]).all(2).float().mean()),
                    "reencode_code_byte_match": float(
                        (encoded["weight"].view(torch.uint8) == weight[ids].view(torch.uint8)).float().mean()),
                    "reencode_scale_match": float((encoded["scale"] == scale[ids]).float().mean()),
                })
            if upstream_op is not None:
                patterns = [name, f"{name}_scale", f"{name}_amax", f"{name}_outer_scale_denominator"]
                source = {p: tensors[p][ids] if tensors[p].ndim and tensors[p].shape[0] == count else tensors[p]
                          for p in patterns if p in tensors}
                native = upstream_op[0].convert(source, patterns, ["out"], model=None, full_layer_name=None)["out"]
                info["bf16_equal_upstream_dequantize_op"] = bool(torch.equal(bf16, native))
                if name == "w13_weight":
                    fused = upstream_op[1].convert({"x": native}, None, ["out"])["out"]
                    info["gate_up_proj_equal_upstream_interleave"] = bool(
                        torch.equal(packed.gate_up_proj(ids).to(torch.bfloat16), fused))
            entry["tensors"][name] = info
        entry["seconds"] = round(time.time() - started, 2)
        per_layer.append(entry)
        log(f"  layer {layer:2d}: " + ", ".join(
            f"{n}={i['scheme']} reenc={i['reencode_code_byte_match']:.4f}"
            f" upstream={i.get('bf16_equal_upstream_dequantize_op')}" for n, i in entry["tensors"].items()))

    def all_true(key: str) -> bool | None:
        values = [t[key] for layer in per_layer for t in layer["tensors"].values() if key in t]
        return all(values) if values else None

    schemes = {layer["layer"]: layer["tensors"]["w13_weight"]["scheme"] for layer in per_layer}
    return {
        "checkpoint": checkpoint_dir.name, "shards": [p.name for p in shards],
        "shard_bytes": {p.name: p.stat().st_size for p in shards},
        "n_tensors": len(header), "families": sorted(families.values(), key=lambda f: f["family"]),
        "footprint_gib": ql.checkpoint_footprint(checkpoint_dir),
        "mtp": ({"n_tensors": len(_header(checkpoint_dir / "mtp.safetensors")),
                 "bytes": (checkpoint_dir / "mtp.safetensors").stat().st_size}
                if (checkpoint_dir / "mtp.safetensors").exists() else None),
        "hf_quant_config": {"quant_method": quant_config.get("quant_method"), "expert_layers": declared},
        "config_quantization_config": config.get("quantization_config"),
        "nvfp4_layers": sorted(k for k, v in schemes.items() if v == "nvfp4"),
        "mxfp8_layers": sorted(k for k, v in schemes.items() if v == "mxfp8"),
        "layers": per_layer,
        "summary": {
            "all_schemes_match_hf_quant_config": all_true("scheme_matches_hf_quant_config"),
            "all_finite": all_true("finite"),
            "all_nvfp4_denominators_6x448": all_true("denominator_is_6x448"),
            "all_bf16_equal_upstream_dequantize_op": all_true("bf16_equal_upstream_dequantize_op"),
            "all_gate_up_proj_equal_upstream_interleave": all_true("gate_up_proj_equal_upstream_interleave"),
            "min_reencode_code_byte_match": min(
                (t["reencode_code_byte_match"] for layer in per_layer for t in layer["tensors"].values()),
                default=None),
            "min_reencode_scale_match": min(
                (t["reencode_scale_match"] for layer in per_layer for t in layer["tensors"].values()), default=None),
        },
    }


def diff_checkpoints(base_dir: Path, target_dir: Path, *, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Compact static summary: which tensors (and stacked expert slices) differ between base and target."""
    import torch
    from safetensors import safe_open

    from explorer.forensics.diff_engine import checkpoint_index

    base_index, target_index = checkpoint_index(base_dir), checkpoint_index(target_dir)
    shared = sorted(set(base_index) & set(target_index))
    handles: dict[str, Any] = {}

    def tensor(index, key):
        path = str(index[key])
        if path not in handles:
            handles[path] = safe_open(path, framework="pt", device="cpu")
        return handles[path].get_tensor(key)

    modified, families, total_bytes, modified_bytes = [], {}, 0, 0
    expert_tensors = expert_slices_checked = expert_slices_modified = 0
    for position, key in enumerate(shared):
        a, b = tensor(base_index, key), tensor(target_index, key)
        nbytes = b.numel() * b.element_size()
        total_bytes += nbytes
        same = a.dtype == b.dtype and a.shape == b.shape and torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
        family = families.setdefault(_tensor_family(key), {"total": 0, "modified": 0, "modified_bytes": 0})
        family["total"] += 1
        if ".mlp.experts." in key:
            expert_tensors += 1
            if a.ndim >= 2 and a.shape == b.shape:
                expert_slices_checked += a.shape[0]
                if not same:
                    flat_a = a.reshape(a.shape[0], -1).view(torch.uint8)
                    flat_b = b.reshape(b.shape[0], -1).view(torch.uint8)
                    expert_slices_modified += int((flat_a != flat_b).any(1).sum())
        if not same:
            family["modified"] += 1
            family["modified_bytes"] += nbytes
            modified_bytes += nbytes
            entry = {"key": key, "dtype": str(b.dtype).replace("torch.", ""), "shape": list(b.shape), "bytes": nbytes}
            if a.shape == b.shape and a.dtype == b.dtype and b.is_floating_point() and b.dtype != torch.float8_e4m3fn:
                delta = b.float() - a.float()
                entry.update({"delta_abs_max": float(delta.abs().max()), "delta_rms": float(delta.pow(2).mean().sqrt()),
                              "base_rms": float(a.float().pow(2).mean().sqrt()),
                              "fraction_changed": float((delta != 0).float().mean())})
            modified.append(entry)
        if position % 200 == 0:
            log(f"  compared {position}/{len(shared)} tensors, {len(modified)} modified so far")
        del a, b
    mtp_identical = None
    if (base_dir / "mtp.safetensors").exists() and (target_dir / "mtp.safetensors").exists():
        mtp_identical = sha256_file(base_dir / "mtp.safetensors") == sha256_file(target_dir / "mtp.safetensors")
    return {
        "kind": "m1_static_summary", "base": base_dir.name, "target": target_dir.name,
        "tensors_total": len(shared), "tensors_modified": len(modified),
        "tensors_only_in_base": sorted(set(base_index) - set(target_index)),
        "tensors_only_in_target": sorted(set(target_index) - set(base_index)),
        "total_bytes": total_bytes, "modified_bytes": modified_bytes,
        "sparse_delta_gib": modified_bytes / float(1 << 30),
        "modified_by_family": {name: stats for name, stats in sorted(families.items()) if stats["modified"]},
        "untouched_families": sorted(name for name, stats in families.items() if not stats["modified"]),
        "stacked_experts": {"tensors": expert_tensors, "slices_checked": expert_slices_checked,
                            "slices_modified": expert_slices_modified,
                            "all_expert_tensors_byte_identical": expert_slices_modified == 0 and not any(
                                ".mlp.experts." in m["key"] for m in modified)},
        "router_weights_modified": sum(1 for m in modified if m["key"].endswith(".mlp.gate.weight")),
        "router_biases_modified": sum(1 for m in modified if m["key"].endswith(".mlp.gate.bias")),
        "embed_modified": any(m["key"].endswith("llm.embed.weight") for m in modified),
        "unembed_modified": any(m["key"].endswith("llm.unembed.weight") for m in modified),
        "mtp_file_identical": mtp_identical,
        "delta_abs_max_overall": max((m.get("delta_abs_max", 0.0) for m in modified), default=0.0),
        "modified": modified,
    }


def cmd_inspect(args: argparse.Namespace) -> int:
    out = Path(args.out)
    report: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "kind": "quant_format_report",
                              "created_utc": utc_now_iso(), "checkpoints": {}}
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    for role, directory in (("base", args.base), ("target", args.target)):
        if not directory:
            continue
        print(f"[inspect] {role}: {directory}", flush=True)
        report["checkpoints"][role] = inspect_checkpoint(Path(directory), sample_experts=args.sample_experts,
                                                         layers=layers, upstream=not args.no_upstream)
        write_json(out / "quant_format_report.json", report)
    if args.base and args.target and not args.skip_diff:
        print("[inspect] base vs target tensor identity", flush=True)
        write_json(out / "m1_static_summary.json", diff_checkpoints(Path(args.base), Path(args.target)))
    print(f"[inspect] wrote {out / 'quant_format_report.json'}")
    return 0


# --------------------------------------------------------------------------- #
# recipe-check sub-command: Mode A elementwise fold + publisher fold receipt (CPU)
# --------------------------------------------------------------------------- #

DEFAULT_DELTAS = "RECIPE/deltas/zero_cool_mini_deltas.safetensors"
# claims of the publisher's fold_receipt.json that describe its build host / run and cannot be re-measured
_RECEIPT_CONTEXT_FIELDS = ("status", "label", "ts", "base", "deltas", "elapsed_s")


def verify_publisher_fold_receipt(receipt: dict[str, Any], *, scale: float, measured: dict[str, Any],
                                  delta_keys: Iterable[str]) -> dict[str, Any]:
    """Check every re-measurable claim of the publisher's ``fold_receipt.json`` (parsed as DATA).

    ``measured`` holds what was measured on the pinned files: ``base_shard_sha256``,
    ``out_shard_sha256``, ``mtp_sha256``, ``deltas_sha256``, ``delta_abs_max_overall`` (the
    intended pre-rounding fold step ``scale * max|delta|``, which is what the receipt
    reports to 6 decimals) and, when a static diff ran, ``total_tensors`` /
    ``modified_tensors`` / ``untouched_byte_exact``. A claim with no measurement is listed ``unverified``,
    never counted as passed; run-context fields are listed ``context_only``. The
    receipt is ``verified`` iff no checked claim mismatches and the scale, shard hashes
    and fold inventory were all checked.
    """
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, claimed: Any, got: Any, ok: bool):
        checks[name] = {"claimed": claimed, "measured": got, "ok": bool(ok)}

    unverified = []
    if "scale" in receipt:
        check("scale", receipt["scale"], scale, float(receipt["scale"]) == float(scale))
    for name in ("base_shard_sha256", "out_shard_sha256", "mtp_sha256", "deltas_sha256"):
        if name not in receipt:
            continue
        if measured.get(name) is None:
            unverified.append(name)
        else:
            check(name, receipt[name], measured[name], str(receipt[name]).lower() == str(measured[name]).lower())
    for name in ("total_tensors", "modified_tensors", "untouched_byte_exact"):
        if name not in receipt:
            continue
        if measured.get(name) is None:
            unverified.append(name)
        else:
            check(name, receipt[name], measured[name], int(receipt[name]) == int(measured[name]))
    if "delta_abs_max_overall" in receipt:
        if measured.get("delta_abs_max_overall") is None:
            unverified.append("delta_abs_max_overall")
        else:  # the receipt rounds to 6 decimals
            got = float(measured["delta_abs_max_overall"])
            check("delta_abs_max_overall", receipt["delta_abs_max_overall"], got,
                  abs(float(receipt["delta_abs_max_overall"]) - got) <= 1e-6)
    if isinstance(receipt.get("fold_stats"), list):
        claimed = sorted(str(row.get("key")) for row in receipt["fold_stats"] if isinstance(row, dict))
        got = sorted(str(key) for key in delta_keys)
        check("fold_stats_keys", f"{len(claimed)} tensors", f"{len(got)} delta tensors", claimed == got)
    known = set(checks) | set(unverified) | set(_RECEIPT_CONTEXT_FIELDS) | {"fold_stats"}
    unknown = sorted(set(receipt) - known)
    required = {"scale", "base_shard_sha256", "out_shard_sha256", "fold_stats_keys"}
    failed = sorted(name for name, info in checks.items() if not info["ok"])
    return {"verified": not failed and required <= set(checks), "checks": checks, "failed": failed,
            "missing_required": sorted(required - set(checks)), "unverified": sorted(unverified),
            "context_only": sorted(set(receipt) & set(_RECEIPT_CONTEXT_FIELDS)), "unknown_fields": unknown}


def compare_fetch_manifests(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Do two fetch manifests of one repo (e.g. workstation vs cluster) pin identical bytes?"""
    def files(manifest):
        return {row["path"]: row.get("sha256") for row in manifest.get("files") or [] if isinstance(row, dict)}

    a, b = files(first), files(second)
    shared = sorted(set(a) & set(b))
    differing = [path for path in shared if a[path] != b[path]]
    weights = [path for path in shared if path.endswith(".safetensors")]
    return {"repo_id": [first.get("repo_id"), second.get("repo_id")],
            "commit_sha": [first.get("commit_sha"), second.get("commit_sha")],
            "same_repo": first.get("repo_id") == second.get("repo_id"),
            "same_commit": bool(first.get("commit_sha")) and first.get("commit_sha") == second.get("commit_sha"),
            "n_files": [len(a), len(b)], "n_shared": len(shared), "n_sha256_differing": len(differing),
            "differing": differing[:20], "only_in_first": sorted(set(a) - set(b))[:20],
            "only_in_second": sorted(set(b) - set(a))[:20],
            "weights_sha256": {path: a[path] for path in weights},
            "identical": (first.get("repo_id") == second.get("repo_id") and bool(shared) and not differing
                          and set(a) == set(b) and first.get("commit_sha") == second.get("commit_sha"))}


def _max_abs(path: Path) -> float:
    """Largest absolute value over every tensor of one safetensors file."""
    from safetensors import safe_open

    peak = 0.0
    with safe_open(str(path), framework="pt", device="cpu") as shard:
        for key in shard.keys():
            peak = max(peak, float(shard.get_tensor(key).float().abs().max()))
    return peak


def cmd_recipe(args: argparse.Namespace) -> int:
    """Mode A recipe audit with the Wave 1 adapter, plus the publisher receipt as data."""
    from explorer.forensics.adapters import recipe_audit

    base, target, out = Path(args.base), Path(args.target), Path(args.out)
    deltas = Path(args.deltas) if args.deltas else target / DEFAULT_DELTAS
    receipt_path = Path(args.receipt) if args.receipt else target / "fold_receipt.json"
    sums_path = Path(args.weights_sha256) if args.weights_sha256 else target / "weights.sha256"
    receipt = read_json(receipt_path) if receipt_path.exists() else None
    scale = float(args.scale) if args.scale is not None else float((receipt or {}).get("scale", 1.0))
    report: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "kind": "m1_recipe_mode_a", "mode": "mode_a",
                              "created_utc": utc_now_iso(), "scale": scale,
                              "scale_source": "cli" if args.scale is not None else "publisher fold_receipt.json",
                              "deltas": deltas.name, "untrusted_data_notice": UNTRUSTED_DATA_NOTICE}
    if not deltas.exists():
        report.update({"status": "SKIPPED_NO_DELTAS", "reason": f"{deltas.name} not present in the target snapshot"})
        write_json(out / "recipe_mode_a.json", report)
        print(f"[recipe] {report['status']}")
        return 0
    started = time.time()
    print(f"[recipe] Mode A elementwise: target == base + {scale} * {deltas.name}", flush=True)
    result = recipe_audit.verify_mode_a_elementwise(
        base, target, deltas, scale, weights_sha256=sums_path if sums_path.exists() else None)
    if result["status"] != recipe_audit.RESIDUAL and not args.skip_rounding_loss:
        result["prefold_rounding_loss"] = recipe_audit.analyze_prefold_rounding_loss(base, target, deltas, scale)
    report.update(result)
    report["seconds"] = round(time.time() - started, 1)
    delta_header = _header(deltas)
    report["delta_tensors"] = {"count": len(delta_header),
                               "dtypes": sorted({info["dtype"] for info in delta_header.values()}),
                               "families": sorted({_tensor_family(key) for key in delta_header})}
    if receipt is not None:
        static = read_json(out / "m1_static_summary.json") if (out / "m1_static_summary.json").exists() else {}
        shard = next((p for p in sorted(base.glob("model-*.safetensors"))), None)
        target_shard = next((p for p in sorted(target.glob("model-*.safetensors"))), None)
        measured = {
            "base_shard_sha256": sha256_file(shard) if shard else None,
            "out_shard_sha256": sha256_file(target_shard) if target_shard else None,
            "mtp_sha256": sha256_file(target / "mtp.safetensors") if (target / "mtp.safetensors").exists() else None,
            "deltas_sha256": sha256_file(deltas),
            "total_tensors": static.get("tensors_total"), "modified_tensors": static.get("tensors_modified"),
            "untouched_byte_exact": (static["tensors_total"] - static["tensors_modified"]) if static else None,
            "delta_abs_max_overall": scale * _max_abs(deltas),
        }
        report["realized_bf16_delta_abs_max"] = static.get("delta_abs_max_overall")
        report["publisher_receipt"] = dict(
            verify_publisher_fold_receipt(receipt, scale=scale, measured=measured, delta_keys=delta_header),
            file=receipt_path.name, sha256=sha256_file(receipt_path))
        # The Wave 1 adapter's own receipt schema is {scale, recipe_scale, tensors, num_tensors} and fails
        # closed on anything else; record what it makes of the publisher's receipt, without gating on it.
        unknown = sorted(set(receipt) - {"scale", "recipe_scale", "tensors", "num_tensors"})
        report["adapter_receipt_schema"] = {
            "publisher_receipt_fields_unknown_to_adapter": unknown,
            "adapter_would_fail_closed": bool(unknown),
            "note": "sweep/forensics_recipe.py --receipt <publisher fold_receipt.json> returns "
                    "UNEXPLAINED_RESIDUAL ('receipt or checksum mismatch') before any tensor is compared; "
                    "Mode A above therefore ran without --receipt and the receipt was checked as data."}
    write_json(out / "recipe_mode_a.json", report)
    receipt_ok = (report.get("publisher_receipt") or {}).get("verified")
    print(f"[recipe] status={report['status']} recipes={report.get('matching_recipes')} "
          f"publisher_receipt_verified={receipt_ok} ({report['seconds']} s)")
    return 0


# --------------------------------------------------------------------------- #
# replay sub-command (GPU): preflight, use_cache check, parity replay, FP32 reference
# --------------------------------------------------------------------------- #


def _role_of_parameter(name: str) -> str:
    if name.startswith("lm_head") or ".lm_head." in name:
        return "unembed"
    if "vision" in name or "multi_modal_projector" in name or "visual" in name:
        return "visual"
    if "embed_tokens" in name or re.search(r"(^|\.)embed(\.|$)", name):
        return "embed"
    return "expert" if ".mlp.experts." in name else "base"


def resident_gib(model) -> dict[str, float]:
    """Bytes of the loaded model's parameters and buffers by role, in GiB."""
    totals = dict.fromkeys(("base", "expert", "embed", "unembed", "visual"), 0)
    seen: set[int] = set()
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        totals[_role_of_parameter(name)] += tensor.numel() * tensor.element_size()
    return {f"{role}_gib": size / float(1 << 30) for role, size in totals.items()}


def runtime_path(expert_weights: str = PINNED_EXPERT_WEIGHTS, compute_dtype: str = PINNED_COMPUTE_DTYPE) -> str:
    """Name of the replay runtime recorded in ``preflight.json`` (always the native transformers class)."""
    weights = "exact_fp32_amax_experts" if expert_weights == "exact_fp32_amax" else "dequantized_experts"
    compute = "" if compute_dtype == "native" else f"_{compute_dtype}_compute"
    return f"native_transformers_bf16_{weights}{compute}"


class Replayer:
    """Greedy, batch-size-1 replay of pinned prompts on one natively loaded checkpoint."""

    def __init__(self, checkpoint_dir: Path, *, device: str | None = None, log: Callable[[str], None] = print,
                 experts_implementation: str = PINNED_EXPERTS_IMPLEMENTATION, use_hub_kernels: bool = False,
                 expert_weights: str = "native_loader", compute_dtype: str = "native",
                 strict_numerics: bool = True):
        if not use_hub_kernels:
            # hermetic replay: transformers must not fetch/execute `kernels-community/*` binaries from the Hub
            os.environ["USE_HUB_KERNELS"] = "NO"
        if expert_weights not in EXPERT_WEIGHT_MODES:
            raise ValueError(f"expert_weights must be one of {EXPERT_WEIGHT_MODES}")
        if compute_dtype not in COMPUTE_DTYPES:
            raise ValueError(f"compute_dtype must be one of {COMPUTE_DTYPES}")
        import torch
        import transformers

        self.experts_implementation, self.use_hub_kernels = experts_implementation, bool(use_hub_kernels)
        self.expert_weights, self.compute_dtype = expert_weights, compute_dtype

        from explorer.forensics import quant_loader as ql

        self.torch, self.ql, self.log = torch, ql, log
        # TF32 off (matmul and cuDNN convolutions), cuDNN autotuning off: one set of kernels for every pass
        self.numerics = ql.set_strict_numerics(tf32=False) if strict_numerics else {"after": ql.backend_flags()}
        self.checkpoint_dir = checkpoint_dir
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.config_json = read_json(checkpoint_dir / "config.json")
        self.quant_config = read_json(checkpoint_dir / "hf_quant_config.json") if (
            checkpoint_dir / "hf_quant_config.json").exists() else {}
        self.transformers_version = transformers.__version__
        self.tokenizer = ql.safe_from_pretrained(transformers.AutoTokenizer.from_pretrained, str(checkpoint_dir),
                                                 local_files_only=True)
        started = time.time()
        self.load_notes: list[str] = []
        self.model = self._load_native(transformers)
        self.model.eval()
        self.load_seconds = time.time() - started
        self.reference_layers: list[dict[str, Any]] = []
        self.expert_repair: dict[str, Any] | None = None
        self.compute: dict[str, Any] | None = None
        if expert_weights == "exact_fp32_amax":
            self.expert_repair = self.repair_expert_weights()
        if compute_dtype != "native":
            self.compute = ql.enable_high_precision_compute(self.model, ql.compute_dtype_of(compute_dtype))
            log(f"compute dtype {compute_dtype}: {self.compute}")
        self.path = runtime_path(expert_weights, compute_dtype)

    def repair_expert_weights(self) -> dict[str, Any]:
        """Overwrite every expert bank with the exact FP32-``amax`` dequantization, then verify by re-reading.

        The verification is a second, read-only pass that decodes the packed checkpoint tensors again and
        compares them bit for bit with the parameters now in the model.
        """
        started = time.time()
        common = dict(config=self.config_json, quant_config=self.quant_config)
        repair = self.ql.repair_native_expert_weights(self.model, self.checkpoint_dir, apply=True, log=self.log, **common)
        verify = self.ql.repair_native_expert_weights(self.model, self.checkpoint_dir, apply=False, **common)
        total = verify["expert_slices"]
        report = {
            "rule": repair["rule"], "expert_slices": total,
            "loader": {key: repair[key] for key in (
                "w13_bit_equal_before", "w2_bit_equal_before", "w13_bit_equal_with_amax_cast_before",
                "w2_bit_equal_with_amax_cast_before", "w13_elements_changed", "w2_elements_changed",
                "w13_max_abs_error_over_expert_max_before", "w2_max_abs_error_over_expert_max_before")},
            "loader_by_scheme": repair["by_scheme"],
            "verified_reread": {"w13_bit_equal": verify["w13_bit_equal_before"],
                                "w2_bit_equal": verify["w2_bit_equal_before"],
                                "all_bit_equal": verify["all_bit_equal_before"], "by_scheme": verify["by_scheme"]},
            "seconds": round(time.time() - started, 1),
        }
        self.log(f"expert weights: loader had w13 {repair['w13_bit_equal_before']}/{total} and w2 "
                 f"{repair['w2_bit_equal_before']}/{total} slices bit-equal to the exact FP32-amax dequantization; "
                 f"after the repair (independent re-read) w13 {verify['w13_bit_equal_before']}/{total}, w2 "
                 f"{verify['w2_bit_equal_before']}/{total} ({report['seconds']} s)")
        if not verify["all_bit_equal_before"]:
            raise RuntimeError("expert weight repair did not verify: the model does not hold the exact dequantization")
        return report

    def _load_native(self, transformers):
        torch, ql = self.torch, self.ql
        kwargs = dict(local_files_only=True, dtype=torch.bfloat16, device_map={"": self.device},
                      experts_implementation=self.experts_implementation)
        if not self.use_hub_kernels:
            kwargs["use_kernels"] = False
        try:
            return ql.load_native(str(self.checkpoint_dir), **kwargs)
        except ql.NativeLoaderUnavailable:
            raise
        except Exception as exc:
            # config.json carries the publisher's serving-side `quantization_config` (modelopt/NVFP4),
            # which transformers has no quantizer for: retry with that block dropped (the experts are
            # dequantized on load by transformers' own conversion mapping either way).
            self.load_notes.append(f"plain native load failed: {type(exc).__name__}: {str(exc)[:300]}")
            config = ql.safe_from_pretrained(transformers.AutoConfig.from_pretrained, str(self.checkpoint_dir),
                                             local_files_only=True)
            if getattr(config, "quantization_config", None) is not None:
                self.load_notes.append("dropped config.quantization_config (publisher serving metadata)")
                try:
                    del config.quantization_config
                except AttributeError:
                    config.quantization_config = None
            return ql.load_native(str(self.checkpoint_dir), config=config, **kwargs)

    # -- prompts ------------------------------------------------------------- #
    def encode(self, messages, tools=None):
        encoded = self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                                     tokenize=True, return_dict=True, return_tensors="pt")
        return encoded["input_ids"].to(self.device)

    def generate(self, input_ids, max_new_tokens: int, *, use_cache: bool = True) -> list[int]:
        import copy

        torch = self.torch
        config = copy.deepcopy(self.model.generation_config)
        config.do_sample, config.num_beams, config.use_cache = False, 1, use_cache
        config.temperature, config.top_p, config.top_k = 1.0, 1.0, None  # inert under greedy decoding
        config.max_new_tokens, config.max_length = int(max_new_tokens), None
        config.repetition_penalty = 1.0
        if config.pad_token_id is None:
            config.pad_token_id = self.tokenizer.pad_token_id
        with torch.inference_mode():
            output = self.model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                         generation_config=config)
        return output[0, input_ids.shape[1]:].tolist()

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=False)

    def eos_ids(self) -> set[int]:
        eos = self.model.generation_config.eos_token_id
        return set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}

    # -- measurements -------------------------------------------------------- #
    def sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()

    def memory(self) -> dict[str, Any]:
        torch = self.torch
        out: dict[str, Any] = dict(resident_gib(self.model))
        if self.device.startswith("cuda"):
            free, total = torch.cuda.mem_get_info(self.device)
            out.update({"vram_total_gib": total / float(1 << 30), "vram_free_gib": free / float(1 << 30),
                        "torch_allocated_gib": torch.cuda.memory_allocated(self.device) / float(1 << 30),
                        "torch_reserved_gib": torch.cuda.memory_reserved(self.device) / float(1 << 30),
                        "gpu_name": torch.cuda.get_device_name(self.device)})
        return out

    def throughput(self, input_ids, *, new_tokens: int = 64) -> dict[str, Any]:
        """Prefill and decode tokens/s on one prompt (after a warm-up pass)."""
        torch = self.torch
        with torch.inference_mode():
            self.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=True)
            self.sync()
            started = time.perf_counter()
            self.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=True)
            self.sync()
            prefill_seconds = time.perf_counter() - started
        started = time.perf_counter()
        one = self.generate(input_ids, 1)
        self.sync()
        first = time.perf_counter() - started
        started = time.perf_counter()
        many = self.generate(input_ids, new_tokens)
        self.sync()
        total = time.perf_counter() - started
        extra = max(len(many) - len(one), 0)
        return {"prompt_tokens": int(input_ids.shape[1]), "prefill_seconds": prefill_seconds,
                "prefill_tok_s": input_ids.shape[1] / max(prefill_seconds, 1e-9),
                "decode_new_tokens": len(many), "decode_seconds": max(total - first, 1e-9),
                "decode_tok_s": (extra / max(total - first, 1e-9)) if extra else None}

    # -- FP32 active-expert reference ---------------------------------------- #
    def expert_modules(self) -> list[tuple[int, str, Any]]:
        return self.ql.expert_modules(self.model)

    def swap_in_reference(self, *, verify: bool = True, quantize_inputs: bool = False,
                          chunk: int = 8) -> dict[str, Any]:
        """Replace every native expert bank by packed tensors + FP32 active-expert dequantization.

        With ``verify`` the native BF16 ``gate_up_proj`` / ``down_proj`` parameters are first
        compared bit-for-bit with ``PackedExperts`` (every expert of every layer) before they
        are freed.
        """
        torch, ql = self.torch, self.ql
        report: dict[str, Any] = {"layers": [], "quantize_inputs": quantize_inputs}
        for layer, name, module in self.expert_modules():
            packed = ql.load_inkling2_experts(self.checkpoint_dir, layer, device=self.device,
                                              config=self.config_json, quant_config=self.quant_config)
            entry: dict[str, Any] = {"layer": layer, "module": name, "scheme": packed.spec("w13_weight").scheme,
                                     "num_experts": packed.num_experts}
            if verify and getattr(module, "gate_up_proj", None) is not None:
                # compare the bank in the model with the exact FP32-amax decode (read-only); the amax-cast
                # columns say whether a mismatch is the transformers 5.26 loader rounding `amax` to BF16
                check = ql.repair_expert_module(module, packed, chunk=chunk, apply=False)
                entry.update({"w13_experts_bit_equal_native": check["w13_bit_equal_before"],
                              "w2_experts_bit_equal_native": check["w2_bit_equal_before"],
                              "w13_experts_bit_equal_native_with_amax_cast": check["w13_bit_equal_with_amax_cast_before"],
                              "w2_experts_bit_equal_native_with_amax_cast": check["w2_bit_equal_with_amax_cast_before"],
                              "w13_max_abs_error_over_expert_max": check["w13_max_abs_error_over_expert_max"],
                              "w2_max_abs_error_over_expert_max": check["w2_max_abs_error_over_expert_max"],
                              "native_dtype": check["native_dtype"]})
            for attribute in ("gate_up_proj", "down_proj"):
                if hasattr(module, attribute):
                    delattr(module, attribute)
            state = {"packed": packed, "quantize_inputs": quantize_inputs}

            def forward(hidden_states, top_k_index, top_k_weights, _state=state):
                bank = _state["packed"]
                invalid = top_k_index >= bank.num_experts  # padding sentinel used by some routers
                if bool(invalid.any()):
                    top_k_index = top_k_index.masked_fill(invalid, 0)
                    top_k_weights = top_k_weights.masked_fill(invalid, 0.0)
                out = bank.forward_active(hidden_states, top_k_index, top_k_weights,
                                          quantize_inputs=_state["quantize_inputs"])
                return out.to(hidden_states.dtype)

            module.forward = forward
            entry["state"] = state
            self.reference_layers.append(entry)
            report["layers"].append({k: v for k, v in entry.items() if k != "state"})
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        self.path = "packed_fp32_active_expert_reference"
        total = sum(layer["num_experts"] for layer in report["layers"])
        if verify and report["layers"] and "w13_experts_bit_equal_native" in report["layers"][0]:
            report["expert_slices"] = total
            rows = report["layers"]
            report["w13_slices_bit_equal_native"] = sum(row["w13_experts_bit_equal_native"] for row in rows)
            report["w2_slices_bit_equal_native"] = sum(row["w2_experts_bit_equal_native"] for row in rows)
            report["all_bit_equal_native"] = (report["w13_slices_bit_equal_native"] == total
                                              and report["w2_slices_bit_equal_native"] == total)
            for name in ("w13", "w2"):
                report[f"{name}_slices_bit_equal_native_with_amax_cast"] = sum(
                    row.get(f"{name}_experts_bit_equal_native_with_amax_cast", 0) for row in rows)
                report[f"{name}_max_abs_error_over_expert_max"] = max(
                    (row.get(f"{name}_max_abs_error_over_expert_max", 0.0) for row in rows), default=0.0)
            report["all_bit_equal_native_with_amax_cast"] = (
                report["w13_slices_bit_equal_native_with_amax_cast"] == total
                and report["w2_slices_bit_equal_native_with_amax_cast"] == total)
            report["by_scheme"] = {scheme: {
                "expert_slices": sum(row["num_experts"] for row in rows if row["scheme"] == scheme),
                "w13_bit_equal_native": sum(row["w13_experts_bit_equal_native"] for row in rows
                                            if row["scheme"] == scheme),
                "w2_bit_equal_native": sum(row["w2_experts_bit_equal_native"] for row in rows
                                           if row["scheme"] == scheme)}
                for scheme in sorted({row["scheme"] for row in rows})}
        return report

    def set_reference_activation_quant(self, enabled: bool):
        for layer in self.reference_layers:
            layer["state"]["quantize_inputs"] = bool(enabled)

    def divergence_margin(self, input_ids, prefix: list[int], token_a: int, token_b: int) -> dict[str, Any]:
        """Uncached logits right after ``prefix``: how close were the two tokens the runs disagreed on?"""
        torch = self.torch
        full = torch.cat([input_ids, torch.tensor([prefix], dtype=input_ids.dtype, device=input_ids.device)], dim=1)
        with torch.inference_mode():
            logits = self.model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits
        last = logits[0, -1].float()
        top = torch.topk(last, 2)
        out = {"top1_token": int(top.indices[0]), "top2_token": int(top.indices[1]),
               "top1_minus_top2_logit": float(top.values[0] - top.values[1])}
        for name, token in (("cached_token", token_a), ("uncached_token", token_b)):
            if 0 <= token < last.shape[0]:
                out[name] = int(token)
                out[f"{name}_logit_below_top1"] = float(top.values[0] - last[token])
        return out

    def teacher_forced_agreement(self, input_ids, continuation: list[int]) -> dict[str, Any]:
        """Argmax agreement of the current path with ``continuation`` when fed that continuation."""
        torch = self.torch
        if not continuation:
            return {"matches": 0, "length": 0}
        full = torch.cat([input_ids, torch.tensor([continuation], device=input_ids.device)], dim=1)
        with torch.inference_mode():
            logits = self.model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits
        predicted = logits[0, input_ids.shape[1] - 1: -1].float().argmax(-1).tolist()
        return {"matches": sum(p == t for p, t in zip(predicted, continuation)), "length": len(continuation)}


def _load_pack_rows(manifest: dict[str, Any], pack_root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    rows: dict[str, dict[str, dict[str, Any]]] = {}
    for suite, pack in (manifest.get("extra") or {}).get("prompt_packs", {}).items():
        path = pack_root / Path(pack["path"]).name
        if sha256_file(path) != pack["sha256"]:
            raise SystemExit(f"prompt pack {path} does not match the SHA-256 pinned in the manifest")
        rows[suite] = {str(row[pack["id_key"]]): row for row in read_jsonl(path)}
    return rows


def _published_lookup(manifest: dict[str, Any], bench_root: Path, role: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for entry in manifest["suites"]:
        info = (entry.get("files") or {}).get(role) or {}
        if entry["replay"] != "supported" or not info.get("path"):
            continue
        path = bench_root / info["path"]
        if info.get("sha256") and sha256_file(path) != info["sha256"]:
            raise SystemExit(f"published result file {path} does not match the manifest SHA-256")
        rows = read_jsonl(path)
        id_key = _first_key(rows[0], _ID_KEYS)
        out[entry["suite"]] = {str(row[id_key]): _as_score(row.get(info["metric_key"])) for row in rows}
    return out


def _parse_shard(value: str | None) -> tuple[int, int] | None:
    """``"K/N"`` -> ``(K, N)``: this job replays every N-th pinned item starting at K."""
    if not value:
        return None
    index, _, count = value.partition("/")
    index, count = int(index), int(count)
    if not 0 <= index < count:
        raise ValueError(f"parity shard must be K/N with 0 <= K < N, got {value!r}")
    return index, count


def _parse_items(value: str | None) -> set[tuple[str, str]]:
    """``"suite/item_id,suite/item_id"`` -> ``{(suite, item_id), ...}`` (diagnostic item filter)."""
    out = set()
    for part in (value or "").split(","):
        part = part.strip()
        if not part:
            continue
        suite, sep, item_id = part.partition("/")
        if not sep or not suite or not item_id:
            raise ValueError(f"--items entries must be suite/item_id, got {part!r}")
        out.add((suite, item_id))
    return out


def _items_file_name(role: str, shard: tuple[int, int] | None = None) -> str:
    return f"replay_{role}_items.jsonl" if shard is None else f"replay_{role}_items.shard{shard[0]}of{shard[1]}.jsonl"


def _parity_todo(manifest: dict[str, Any]) -> list[tuple[str, str]]:
    suites = {entry["suite"]: entry for entry in manifest["suites"] if entry["replay"] == "supported"}
    return [(name, item_id) for name in sorted(suites) for item_id in suites[name]["item_ids"]]


def _items_files(out: Path, role: str, extra_dirs: Iterable[str | os.PathLike[str]] = ()) -> list[Path]:
    return [path for directory in [*(Path(d) for d in extra_dirs), out]
            for path in sorted(directory.glob(f"replay_{role}_items*.jsonl"))]


def _load_parity_records(out: Path, role: str, manifest_sha256: str,
                         extra_dirs: Iterable[str | os.PathLike[str]] = ()) -> dict[tuple[str, str], dict[str, Any]]:
    """Per-item parity records of ``role`` from every items file (all shards) in ``out`` and ``extra_dirs``.

    Records written for another manifest or another checkpoint role are refused.
    """
    done: dict[tuple[str, str], dict[str, Any]] = {}
    for path in _items_files(out, role, extra_dirs):
        for record in read_jsonl(path):
            if record.get("manifest_sha256", manifest_sha256) != manifest_sha256:
                raise SystemExit(f"{path.name}: record made with a different parity manifest")
            if record.get("role", role) != role:
                raise SystemExit(f"{path.name}: record belongs to checkpoint role {record.get('role')!r}")
            done[(record["suite"], record["item_id"])] = record
    return done


def _parity_block(todo: list[tuple[str, str]], done: dict[tuple[str, str], dict[str, Any]], out: Path, role: str,
                  shard: tuple[int, int] | None = None,
                  extra_dirs: Iterable[str | os.PathLike[str]] = ()) -> dict[str, Any]:
    records = [done[key] for key in todo if key in done]
    return {"n_items": len(records), "n_expected": len(todo), "complete": len(records) == len(todo),
            "wall_seconds": round(sum(float(r.get("seconds") or 0.0) for r in records), 1),
            "completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in records),
            "shard": None if shard is None else f"{shard[0]}/{shard[1]}",
            "items_files": sorted({p.name for p in _items_files(out, role, extra_dirs)}),
            "items": [{k: r[k] for k in ("suite", "item_id", "ours", "published", "finish_reason",
                                         "completion_tokens", "pred", "gold")} for r in records]}


def cmd_merge(args: argparse.Namespace) -> int:
    """Rebuild ``replay_<role>.json``'s parity block from every shard's items file (CPU, no model)."""
    out = Path(args.out)
    manifest = read_json(out / "parity_manifest.json")
    if not verify_manifest_hash(manifest):
        raise SystemExit("parity manifest hash mismatch")
    for role in ROLES if args.role == "all" else (args.role,):
        path = out / f"replay_{role}.json"
        if not path.exists():
            raise SystemExit(f"{path.name} is missing: the main replay job writes it")
        result = read_json(path)
        if result.get("manifest_sha256") != manifest["manifest_sha256"]:
            raise SystemExit(f"{path.name} was produced with a different parity manifest")
        done = _load_parity_records(out, role, manifest["manifest_sha256"])
        result["parity"] = dict(_parity_block(_parity_todo(manifest), done, out, role), merged_utc=utc_now_iso())
        write_json(path, result)
        print(f"[merge] {role}: {result['parity']['n_items']}/{result['parity']['n_expected']} items from "
              f"{result['parity']['items_files']} (complete: {result['parity']['complete']})")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    role, checkpoint, out = args.role, Path(args.checkpoint), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_json(args.manifest)
    if not verify_manifest_hash(manifest):
        raise SystemExit("parity manifest hash mismatch: refusing to run on an edited manifest")
    template_sha = sha256_file(checkpoint / "chat_template.jinja")
    if template_sha != manifest["chat_template"]["sha256"][role]:
        raise SystemExit(f"chat template SHA-256 {template_sha} differs from the manifest pin for {role}")
    source = Path(args.benchmark_source) if args.benchmark_source else checkpoint
    pack_root = source / DEFAULT_PROMPT_PACK_SUBDIR
    bench_root = source / manifest.get("benchmark_subdir", DEFAULT_BENCHMARK_SUBDIR)
    rows = _load_pack_rows(manifest, pack_root)
    published = _published_lookup(manifest, bench_root, role)
    suites = {entry["suite"]: entry for entry in manifest["suites"] if entry["replay"] == "supported"}
    phases = set(args.phases.split(","))
    log_path = out / f"replay_{role}.log"

    def log(message: str):
        line = f"[{utc_now_iso()}] [{role}] {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    result_path = out / f"replay_{role}.json"
    result: dict[str, Any] = read_json(result_path) if result_path.exists() and args.resume else {}
    result.update({"schema_version": SCHEMA_VERSION, "kind": "m0_parity_replay", "role": role,
                   "checkpoint": checkpoint.name, "manifest_sha256": manifest["manifest_sha256"],
                   "chat_template_sha256": template_sha, "updated_utc": utc_now_iso()})

    def save():
        result["updated_utc"] = utc_now_iso()
        write_json(result_path, result)

    decoding = manifest.get("decoding") or {}
    pinned = {"expert_weights": decoding.get("expert_weights", "native_loader"),
              "compute_dtype": decoding.get("compute_dtype", "native")}
    runtime = {"expert_weights": args.expert_weights or pinned["expert_weights"],
               "compute_dtype": args.compute_dtype or pinned["compute_dtype"]}
    parity_path, only_items = args.parity_path or "native", _parse_items(args.items)
    if parity_path != "native" or only_items:
        pinned = dict(pinned, parity_path="native", items="all pinned")
        runtime = dict(runtime, parity_path=parity_path, items=sorted("/".join(i) for i in only_items) or "all pinned")
    if runtime != pinned:
        # diagnostic ablation: finalize refuses to gate on a replay that left the pinned protocol
        result["protocol_override"] = {"pinned": pinned, "used": runtime}
        log(f"PROTOCOL OVERRIDE (diagnostic run, not a gate result): {result['protocol_override']}")
    else:
        result.pop("protocol_override", None)
    replayer = Replayer(checkpoint, device=args.device, log=log,
                        experts_implementation=decoding.get("experts_implementation", PINNED_EXPERTS_IMPLEMENTATION),
                        use_hub_kernels=bool(decoding.get("use_hub_kernels", False)),
                        expert_weights=runtime["expert_weights"], compute_dtype=runtime["compute_dtype"])
    torch = replayer.torch
    try:
        experts_implementation = replayer.model.get_experts_implementation()
    except Exception as exc:  # informational only
        experts_implementation = f"unavailable ({type(exc).__name__})"
    result.update({"transformers_version": replayer.transformers_version, "torch_version": torch.__version__,
                   "experts_implementation": experts_implementation,
                   "use_hub_kernels_env": os.environ.get("USE_HUB_KERNELS"),
                   "model_use_kernels": bool(getattr(replayer.model, "use_kernels", False)),
                   "device": replayer.device, "load_seconds": replayer.load_seconds,
                   "load_notes": replayer.load_notes, "native_class": type(replayer.model).__name__,
                   "trust_remote_code": False, "eos_token_ids": sorted(replayer.eos_ids()),
                   "runtime_path": replayer.path, "expert_weights": replayer.expert_weights,
                   "compute_dtype": replayer.compute_dtype, "compute": replayer.compute,
                   "numerics": replayer.numerics,
                   "attention_implementation": getattr(replayer.model.config.get_text_config(),
                                                       "_attn_implementation", None)})
    if replayer.expert_repair is not None:
        result["expert_weight_repair"] = replayer.expert_repair
    rendered = replayer.tokenizer.apply_chat_template([{"role": "user", "content": "ping"}], tokenize=False,
                                                      add_generation_prompt=True)
    result["chat_template_probe"] = {"rendered": rendered, "sha256": sha256_bytes(rendered.encode("utf-8"))}
    log(f"loaded {type(replayer.model).__name__} in {replayer.load_seconds:.1f}s "
        f"(transformers {replayer.transformers_version}); notes={replayer.load_notes}")

    def prompt_ids(suite: str, item_id: str):
        entry = suites[suite]
        messages, tools = build_messages(entry["prompt_builder"], rows[suite][item_id])
        return replayer.encode(messages, tools)

    # ---- preflight: memory + throughput on the native path ------------------ #
    if "preflight" in phases:
        memory = replayer.memory()
        probe = manifest["use_cache_check"]["items"][0]
        ids = prompt_ids(probe["suite"], probe["item_id"])
        long_ids = ids.repeat(1, max(1, 512 // ids.shape[1]))[:, :512] if ids.shape[1] < 512 else ids[:, :512]
        speed = replayer.throughput(ids)
        prefill = replayer.throughput(long_ids, new_tokens=2)
        speed.update({"prefill_tok_s": prefill["prefill_tok_s"], "prefill_prompt_tokens": prefill["prompt_tokens"],
                      "prefill_seconds": prefill["prefill_seconds"]})
        mtp = None
        mtp_path = checkpoint / "mtp.safetensors"
        if mtp_path.exists():
            holder = type("MtpHolder", (), {"mtp": None})()
            with replayer.ql.mtp_on_demand(holder, mtp_path, device=replayer.device) as state:
                mtp = {"mtp_gib": state["mtp_gib"], "n_tensors": len(state["tensors"]), "loaded_on": replayer.device}
            mtp["unloaded_after_use"] = holder.mtp is None
        result["preflight_native"] = {"memory": memory, "throughput": speed, "mtp": mtp,
                                      "mem_available_gib": replayer.ql.mem_available_gib(),
                                      "path": replayer.path}
        log(f"native memory {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in memory.items()})}")
        log(f"native throughput prefill={speed['prefill_tok_s']:.1f} tok/s decode={speed['decode_tok_s']} tok/s")
        save()

    # ---- use_cache=True vs use_cache=False ---------------------------------- #
    if "use_cache" in phases:
        spec, items = manifest["use_cache_check"], []
        for item in spec["items"][: args.short_limit or None]:
            ids = prompt_ids(item["suite"], item["item_id"])
            cached = replayer.generate(ids, spec["max_new_tokens"], use_cache=True)
            uncached = replayer.generate(ids, spec["max_new_tokens"], use_cache=False)
            compare = greedy_agreement(cached, uncached, spec["max_new_tokens"])
            margin = None
            first = compare["first_diff_index"]
            if first is not None and first < min(len(cached), len(uncached)):
                margin = replayer.divergence_margin(ids, cached[:first], cached[first], uncached[first])
            # teacher-forced on the cached continuation: the same tokens through one full pass and through
            # prefill + 1-token steps (no branching on a near-tie)
            with torch.inference_mode():
                gap = replayer.ql.cached_vs_uncached_logits(replayer.model, ids, cached)
            gap = {key: value for key, value in gap.items() if not key.endswith("_per_position")}
            items.append(dict(item, prompt_tokens=int(ids.shape[1]), n_cached=len(cached), n_uncached=len(uncached),
                              exact=cached == uncached, first_diff_index=first,
                              agreement=compare["agreement"], divergence_margin=margin, teacher_forced=gap))
            log(f"use_cache {item['suite']}/{item['item_id']}: exact={cached == uncached} "
                f"first_diff={compare['first_diff_index']} teacher-forced max|dlogit| over top-{gap['top_k']} "
                f"{gap['max_abs_diff_top_k']:.3e} argmax mismatches {gap['argmax_mismatches']}")
        result["use_cache_check"] = {
            "n_items": len(items), "n_exact_match": sum(i["exact"] for i in items),
            "max_new_tokens": spec["max_new_tokens"], "items": items,
            "teacher_forced_max_abs_logit_diff_top_k": max((i["teacher_forced"]["max_abs_diff_top_k"] for i in items),
                                                           default=None),
            "teacher_forced_argmax_mismatches": sum(i["teacher_forced"]["argmax_mismatches"] for i in items)}
        save()

    # ---- parity replay ------------------------------------------------------ #
    if "parity" in phases:
        shard = _parse_shard(args.parity_shard)
        items_path = out / _items_file_name(role, shard)
        extra_dirs = args.extra_items_dir or []
        done = _load_parity_records(out, role, manifest["manifest_sha256"], extra_dirs) if args.resume else {}
        todo = _parity_todo(manifest)
        if args.limit:
            todo = todo[: args.limit]
        mine = todo if shard is None else todo[shard[0]::shard[1]]
        if only_items:
            unknown = sorted(only_items - set(todo))
            if unknown:
                raise SystemExit(f"--items not among the pinned parity items: {unknown}")
            mine = [key for key in mine if key in only_items]
        if parity_path == "native_act_quant":
            # diagnostic: the pinned runtime plus the simulated expert-input activation quantization that
            # hf_quant_config.json declares and the publisher's serving stack applies (never a gate result)
            result["parity_path"] = dict(replayer.ql.enable_expert_activation_quant(
                replayer.model, replayer.quant_config,
                replayer.ql.compute_dtype_of(replayer.compute_dtype) or torch.float32), path=parity_path)
            log(f"parity on the {parity_path} path (diagnostic): {result['parity_path']}")
        elif parity_path != "native":
            # diagnostic: replay parity items on the packed FP32 active-expert path, optionally with the
            # same activation quantization
            swap = replayer.swap_in_reference(verify=False, quantize_inputs=parity_path == "reference_act_quant")
            result["parity_path"] = {"path": parity_path, "quantize_inputs": swap["quantize_inputs"],
                                     "layers": len(swap["layers"])}
            log(f"parity on the {parity_path} path (diagnostic)")
        eos = replayer.eos_ids()
        with open(items_path, "a", encoding="utf-8") as handle:
            for position, (name, item_id) in enumerate(mine):
                if (name, item_id) in done:
                    continue
                entry = suites[name]
                ids = prompt_ids(name, item_id)
                started = time.time()
                tokens = replayer.generate(ids, entry["max_new_tokens"])
                seconds = time.time() - started
                text = replayer.decode(tokens)
                parsed = parse_model_output(text)
                grade = grade_item(entry["grader"], rows[name][item_id], parsed)
                finish = ("tool_calls" if parsed["tool_calls"] else "stop") if (tokens and tokens[-1] in eos) else "length"
                record = {
                    "suite": name, "item_id": item_id, "ours": bool(grade["ours"]), "pred": grade["pred"],
                    "gold": grade["gold"], "published": published.get(name, {}).get(item_id),
                    "finish_reason": finish, "prompt_tokens": int(ids.shape[1]), "completion_tokens": len(tokens),
                    "seconds": round(seconds, 2), "tok_s": round(len(tokens) / max(seconds, 1e-9), 2),
                    "prompt_ids_sha256": sha256_bytes(json.dumps(ids[0].tolist()).encode()),
                    "output_ids_sha256": sha256_bytes(json.dumps(tokens).encode()),
                    "first_tokens": tokens[:64], "content": parsed["content"][:2000],
                    "reasoning_chars": len(parsed["reasoning"]), "role": role,
                    "manifest_sha256": manifest["manifest_sha256"],
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                done[(name, item_id)] = record
                log(f"parity {position + 1}/{len(mine)} {name}/{item_id}: ours={record['ours']} "
                    f"published={record['published']} tokens={len(tokens)} finish={finish} {seconds:.1f}s")
        result["parity"] = _parity_block(todo, done, out, role, shard, extra_dirs)
        save()

    # ---- FP32 active-expert reference dequantization cross-check ------------ #
    if "reference" in phases:
        spec = manifest["ref_dequant_check"]
        native = []
        for item in spec["items"][: args.short_limit or None]:
            ids = prompt_ids(item["suite"], item["item_id"])
            native.append((item, ids, replayer.generate(ids, spec["max_new_tokens"])))
        log("native 64-token continuations captured; swapping in packed FP32 active-expert reference")
        swap = replayer.swap_in_reference(verify=True, quantize_inputs=False)
        log(f"weights: w13 {swap.get('w13_slices_bit_equal_native')}/{swap.get('expert_slices')} and w2 "
            f"{swap.get('w2_slices_bit_equal_native')}/{swap.get('expert_slices')} expert slices bit-equal to native")
        packed_memory = replayer.memory()
        items, matches, forced_matches, forced_total = [], 0, 0, 0
        for item, ids, native_tokens in native:
            started = time.time()
            reference = replayer.generate(ids, spec["max_new_tokens"])
            seconds = time.time() - started
            compare = greedy_agreement(native_tokens, reference, spec["max_new_tokens"])
            forced = replayer.teacher_forced_agreement(ids, native_tokens)
            matches += compare["matches"]
            forced_matches += forced["matches"]
            forced_total += forced["length"]
            items.append(dict(item, agreement=compare["agreement"], first_diff_index=compare["first_diff_index"],
                              exact=compare["exact"], n_native=len(native_tokens), n_reference=len(reference),
                              teacher_forced_matches=forced["matches"], teacher_forced_length=forced["length"],
                              seconds=round(seconds, 2)))
            log(f"reference {item['suite']}/{item['item_id']}: agreement={compare['agreement']:.4f} "
                f"first_diff={compare['first_diff_index']} teacher_forced={forced['matches']}/{forced['length']}")
        total = len(items) * spec["max_new_tokens"]
        packed_speed = replayer.throughput(native[0][1]) if native else None
        result["ref_dequant_check"] = {
            "n_items": len(items), "max_new_tokens": spec["max_new_tokens"],
            "agreement": matches / total if total else None, "n_exact_items": sum(i["exact"] for i in items),
            "teacher_forced_agreement": forced_matches / forced_total if forced_total else None,
            "definition": "position-wise agreement of free-running greedy 64-token continuations, "
                          "native transformers (BF16 dequantized experts) vs FP32 active-expert reference",
            "items": items, "weights": swap,
            "packed_path": {"memory": packed_memory, "throughput": packed_speed},
        }
        save()
        if "act_quant" in phases:
            replayer.set_reference_activation_quant(True)
            items, matches = [], 0
            for item, ids, native_tokens in native:
                simulated = replayer.generate(ids, spec["max_new_tokens"])
                compare = greedy_agreement(native_tokens, simulated, spec["max_new_tokens"])
                matches += compare["matches"]
                items.append(dict(item, agreement=compare["agreement"], first_diff_index=compare["first_diff_index"]))
                log(f"act-quant {item['suite']}/{item['item_id']}: agreement={compare['agreement']:.4f}")
            result["activation_quant_diagnostic"] = {
                "n_items": len(items), "max_new_tokens": spec["max_new_tokens"],
                "agreement_vs_native": matches / total if total else None, "items": items,
                "simulation": "expert-input fake quantization per hf_quant_config.json (NVFP4 per-token amax + "
                              "fouroversix_mae, MXFP8 block 32) on the FP32 reference path; informational only",
            }
            replayer.set_reference_activation_quant(False)
            save()
    save()
    log(f"wrote {result_path}")
    return 0


# --------------------------------------------------------------------------- #
# finalize sub-command: verdict + m0_preflight.json + m0_parity_report.md
# --------------------------------------------------------------------------- #


def measurements_from_replays(manifest: dict[str, Any], replays: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Shape per-checkpoint replay results into :func:`evaluate_m0_parity_verdict` arguments."""
    granularity = manifest["publisher_granularity"]
    suites = {e["suite"]: e for e in manifest["suites"] if e["replay"] == "supported"}
    sides: dict[str, Any] = {}
    for role in ROLES:
        items = ((replays.get(role) or {}).get("parity") or {}).get("items") or []
        if granularity == "per_item":
            sides[role] = {"items": items}
            continue
        per_suite = []
        for name, entry in sorted(suites.items()):
            scores = [_as_score(i["ours"]) for i in items if i["suite"] == name and _as_score(i["ours"]) is not None]
            p_pub = (entry.get("published_aggregate") or {}).get(role)
            if p_pub is None:
                continue
            suite = {"suite": name, "metric": entry["metric"], "p_pub": p_pub, "suite_size": entry["suite_size"]}
            if entry["metric"] == "binary":
                suite.update({"n": len(scores), "k": int(sum(scores))})
            else:
                suite["scores"] = scores
            per_suite.append(suite)
        sides[role] = {"suites": per_suite}

    def per_role(key: str, fields: tuple[str, ...]) -> dict[str, Any]:
        return {role: {f: ((replays.get(role) or {}).get(key) or {}).get(f) for f in fields} for role in ROLES}

    return {"publisher_granularity": granularity, "base": sides["base"], "target": sides["target"],
            "use_cache_check": per_role("use_cache_check", ("n_items", "n_exact_match")),
            "ref_dequant_check": per_role("ref_dequant_check", ("n_items", "agreement", "max_new_tokens"))
            if any((replays.get(role) or {}).get("ref_dequant_check") for role in ROLES) else None}


def aggregate_diagnostics(manifest: dict[str, Any], replays: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Informational per-suite interval tests against the published FULL-suite aggregates."""
    out: dict[str, Any] = {}
    for role in ROLES:
        items = ((replays.get(role) or {}).get("parity") or {}).get("items") or []
        out[role] = []
        for entry in manifest["suites"]:
            if entry["replay"] != "supported":
                continue
            scores = [_as_score(i["ours"]) for i in items if i["suite"] == entry["suite"]]
            published = [_as_score(i["published"]) for i in items if i["suite"] == entry["suite"]]
            p_pub = (entry.get("published_aggregate") or {}).get(role)
            if not scores or p_pub is None:
                continue
            check = binary_interval_check(int(sum(scores)), len(scores), p_pub)
            check.update({"suite": entry["suite"], "suite_size": entry["suite_size"],
                          "published_on_pinned": _mean(p for p in published if p is not None),
                          "agreement": _mean(1.0 if o == p else 0.0 for o, p in zip(scores, published)
                                             if p is not None)})
            out[role].append(check)
    return out


def build_preflight(manifest, replays, verdict, static_summary, quant_report, *, hardware: str | None = None) -> dict:
    from explorer.forensics import quant_loader as ql

    base = replays.get("base") or {}
    native = base.get("preflight_native") or {}
    memory, speed = native.get("memory") or {}, native.get("throughput") or {}
    name = (memory.get("gpu_name") or "").lower()
    hardware = hardware or ("h200" if "h200" in name else "h100" if "h100" in name else "rtx5090" if "5090" in name
                            else "h100")
    sparse = (static_summary or {}).get("sparse_delta_gib") or 0.0
    mtp = (native.get("mtp") or {}).get("mtp_gib") or 0.0
    native_weights = sum(memory.get(k) or 0.0 for k in ("base_gib", "expert_gib", "embed_gib", "visual_gib"))
    report = ql.preflight_report(
        base_weights_gib=native_weights, unembed_gib=memory.get("unembed_gib") or 0.0, mtp_gib=mtp,
        sparse_delta_gib=sparse, hardware=hardware, vram_total_gib=memory.get("vram_total_gib"),
        vram_free_gib=memory.get("vram_free_gib"), mode="overlay_path_a",
        prefill_tok_s=speed.get("prefill_tok_s"), decode_tok_s=speed.get("decode_tok_s"),
        mem_available=native.get("mem_available_gib"))
    if memory.get("vram_free_gib") is not None:
        # measured free VRAM is taken with W_base alone; the sparse overlay is not resident yet
        report["kv_headroom_gib"] = memory["vram_free_gib"] - sparse
        report["kv_headroom_source"] = "measured_free_vram_minus_sparse_delta"
        report["headroom_ok"] = report["kv_headroom_gib"] >= report["required_headroom_gib"]
    footprint = ((quant_report or {}).get("checkpoints") or {}).get("base", {}).get("footprint_gib") or {}
    packed_base = footprint.get("base_gib")
    packed = {"source": "safetensors headers (experts kept packed NVFP4/MXFP8; embed on CPU, vision unloaded)",
              "base_weights_gib": packed_base, "unembed_gib": footprint.get("unembed_gib"),
              "embed_gib_cpu": footprint.get("embed_gib"), "visual_gib_unloaded": footprint.get("visual_gib"),
              "mtp_gib_on_demand": footprint.get("mtp_gib")}
    if packed_base is not None:
        packed["rtx5090"] = ql.preflight_report(
            base_weights_gib=packed_base, unembed_gib=footprint.get("unembed_gib") or 0.0,
            mtp_gib=footprint.get("mtp_gib") or 0.0, sparse_delta_gib=sparse, hardware="rtx5090",
            mode="overlay_path_a", mem_available=native.get("mem_available_gib"))
    packed_run = ((base.get("ref_dequant_check") or {}).get("packed_path")) or {}
    packed["measured_on_this_gpu"] = packed_run
    report.update({
        "kind": "m0_preflight", "created_utc": utc_now_iso(), "parity_verdict": verdict["parity_verdict"],
        "parity_mode": verdict["mode"], "blocking_reasons": verdict["blocking_reasons"],
        "manifest_sha256": manifest["manifest_sha256"], "runtime_path": native.get("path"),
        "native_weight_breakdown_gib": {k: memory.get(k) for k in ("base_gib", "expert_gib", "embed_gib",
                                                                   "unembed_gib", "visual_gib")},
        "gpu_name": memory.get("gpu_name"), "packed_path": packed,
        "native_path_fits_rtx5090": (native_weights + (memory.get("unembed_gib") or 0.0)) <= 32.0 - 4.0,
        "per_checkpoint": {role: {
            "preflight_native": (replays.get(role) or {}).get("preflight_native"),
            "transformers_version": (replays.get(role) or {}).get("transformers_version"),
            "load_notes": (replays.get(role) or {}).get("load_notes"),
            "runtime": runtime_record(replays.get(role) or {}),
        } for role in ROLES},
        "runtime": dict(runtime_record(base), pinned={
            key: (manifest.get("decoding") or {}).get(key)
            for key in ("experts_implementation", "use_hub_kernels", "expert_weights", "compute_dtype", "tf32",
                        "cudnn_deterministic")}),
        "verdict": verdict,
    })
    return report


def runtime_record(replay: dict[str, Any]) -> dict[str, Any]:
    """What one replay actually ran: loader class, safety pins, expert-weight repair and numerics."""
    repair = replay.get("expert_weight_repair") or {}
    cache = replay.get("use_cache_check") or {}
    return {
        "framework": "pytorch + transformers (native model class, no remote code)",
        "native_class": replay.get("native_class"), "transformers_version": replay.get("transformers_version"),
        "torch_version": replay.get("torch_version"), "trust_remote_code": replay.get("trust_remote_code"),
        "runtime_path": replay.get("runtime_path") or (replay.get("preflight_native") or {}).get("path"),
        "experts_implementation": replay.get("experts_implementation"),
        "use_hub_kernels_env": replay.get("use_hub_kernels_env"), "model_use_kernels": replay.get("model_use_kernels"),
        "attention_implementation": replay.get("attention_implementation"),
        "expert_weights": replay.get("expert_weights"), "compute_dtype": replay.get("compute_dtype"),
        "compute": replay.get("compute"), "numerics": (replay.get("numerics") or {}).get("after"),
        "protocol_override": replay.get("protocol_override"),
        "expert_weight_repair": {
            "expert_slices": repair.get("expert_slices"), "loader": repair.get("loader"),
            "verified_reread": {key: (repair.get("verified_reread") or {}).get(key)
                                for key in ("w13_bit_equal", "w2_bit_equal", "all_bit_equal")},
        } if repair else None,
        "use_cache": {key: cache.get(key) for key in (
            "n_items", "n_exact_match", "teacher_forced_max_abs_logit_diff_top_k",
            "teacher_forced_argmax_mismatches")} if cache else None,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "NO"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(manifest, replays, verdict, preflight, diagnostics, static_summary, quant_report,
                  extras: dict[str, Any]) -> str:
    lines = ["# M0-Runtime Parity Report", "",
             f"- Generated: {utc_now_iso()}",
             f"- Parity manifest SHA-256: `{manifest['manifest_sha256']}` (seed `{manifest['seed']}`)",
             f"- Publisher granularity: `{manifest['publisher_granularity']}` -> gate mode `{verdict['mode']}`",
             f"- **Verdict: `{verdict['parity_verdict']}`**" + ("  (blocks M2)" if verdict["blocks_m2"] else ""), ""]
    lines += ["## Checkpoints", "", "| Role | Repo | Commit | Chat template SHA-256 |", "|---|---|---|---|"]
    for role in ROLES:
        info = manifest["checkpoints"][role]
        lines.append(f"| {role} | `{info.get('repo_id')}` | `{info.get('commit_sha')}` | "
                     f"`{manifest['chat_template']['sha256'][role]}` |")
    decoding = manifest["decoding"]
    lines += ["", "## Pinned protocol", "",
              f"- Greedy decoding: `do_sample={decoding['do_sample']}`, `temperature={decoding['temperature']}`, "
              f"`top_p={decoding['top_p']}`, batch size 1, `use_cache={decoding['use_cache']}`",
              f"- Expert kernel: `experts_implementation={decoding.get('experts_implementation')}` for prefill, "
              f"cached and uncached decode; Hub kernels (`USE_HUB_KERNELS`): "
              f"{'on' if decoding.get('use_hub_kernels') else 'off'}",
              f"- Expert weights: `{decoding.get('expert_weights', 'native_loader')}`; arithmetic: "
              f"`compute_dtype={decoding.get('compute_dtype', 'native')}`, TF32 "
              f"{'on' if decoding.get('tf32', True) else 'off'}, cuDNN deterministic: "
              f"{_fmt(bool(decoding.get('cudnn_deterministic', False)))}",
              f"- `max_new_tokens`: {json.dumps(decoding['max_new_tokens'], sort_keys=True)}",
              f"- Reasoning effort: {manifest['chat_template']['reasoning_effort']}", "",
              "| Suite | Replay | Pinned / size | Metric | Published base | Published target |",
              "|---|---|---|---|---|---|"]
    for entry in manifest["suites"]:
        agg = entry.get("published_aggregate") or {}
        lines.append(f"| {entry['suite']} | {entry['replay']} | {entry['n_pinned']} / {entry['suite_size']} | "
                     f"{entry['metric']} | {_fmt(agg.get('base'))} | {_fmt(agg.get('target'))} |")
    skipped = [e for e in manifest["suites"] if e["replay"] != "supported"]
    if skipped:
        lines += ["", "Suites not replayed:"] + [f"- `{e['suite']}`: {e['replay_reason']}" for e in skipped]
    lines += ["", "## Gate checks", "", "| Check | Passed | Detail |", "|---|---|---|"]
    for check in verdict["checks"] + [dict(c, name=c["name"] + " (informational)")
                                      for c in verdict["informational_checks"]]:
        detail = canonical_json(check["detail"])
        lines.append(f"| {check['name']} | {_fmt(bool(check['passed']))} | `{detail[:300]}` |")
    if verdict["blocking_reasons"]:
        lines += ["", "Blocking reasons:"] + [f"- {reason[:500]}" for reason in verdict["blocking_reasons"]]
    lines += ["", "## Replay measurements", "",
              "| Role | Suite | n | Ours | Published (pinned) | Published (full suite) | Agreement | "
              "Clopper–Pearson 95% CI of ours | Full-suite aggregate inside CI |", "|---|---|---|---|---|---|---|---|---|"]
    for role in ROLES:
        for row in diagnostics.get(role, []):
            lines.append(f"| {role} | {row['suite']} | {row['n']} | {_fmt(row['p_hat'])} | "
                         f"{_fmt(row['published_on_pinned'])} | {_fmt(row['p_pub'])} | {_fmt(row['agreement'])} | "
                         f"[{_fmt(row['ci_low'])}, {_fmt(row['ci_high'])}] | {_fmt(bool(row['passed']))} |")
    lines += ["", "The interval columns are informational in per-item mode (the gate is per-item agreement).", ""]
    disagreements = [(role, item) for role in ROLES
                     for item in ((replays.get(role) or {}).get("parity") or {}).get("items") or []
                     if _as_score(item.get("published")) is not None
                     and (_as_score(item.get("ours")) >= 0.5) != (_as_score(item.get("published")) >= 0.5)]
    if disagreements:
        lines += ["### Per-item verdict disagreements", "",
                  "| Role | Suite | Item | Ours | Published | Our finish reason | Our completion tokens |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {role} | {item['suite']} | {item['item_id']} | {_fmt(bool(item['ours']))} | "
                  f"{_fmt(bool(_as_score(item['published']) >= 0.5))} | {item.get('finish_reason')} | "
                  f"{item.get('completion_tokens')} |" for role, item in disagreements]
        lines.append("")
    for role in ROLES:
        items = ((replays.get(role) or {}).get("parity") or {}).get("items") or []
        capped = sum(item.get("finish_reason") == "length" for item in items)
        if items:
            lines.append(f"- {role}: {capped} of {len(items)} replayed items stopped at the `max_new_tokens` cap; "
                         f"{sum(int(item.get('completion_tokens') or 0) for item in items)} completion tokens in total")
    lines.append("")
    for role in ROLES:
        replay = replays.get(role) or {}
        cache, ref = replay.get("use_cache_check") or {}, replay.get("ref_dequant_check") or {}
        weights = ref.get("weights") or {}
        act = replay.get("activation_quant_diagnostic") or {}
        parity = replay.get("parity") or {}
        repair = replay.get("expert_weight_repair") or {}
        loader, reread = repair.get("loader") or {}, repair.get("verified_reread") or {}
        numerics = (replay.get("numerics") or {}).get("after") or {}
        lines += [f"### {role} (`{manifest['checkpoints'][role].get('repo_id')}`)", "",
                  f"- Loader: `{replay.get('native_class')}`, transformers `{replay.get('transformers_version')}`, "
                  f"`trust_remote_code=False`; notes: {replay.get('load_notes') or 'none'}",
                  f"- Runtime path: `{replay.get('runtime_path') or (replay.get('preflight_native') or {}).get('path')}`"
                  f"; attention `{replay.get('attention_implementation')}`; compute `{replay.get('compute_dtype')}` "
                  f"({canonical_json(replay.get('compute'))[:300]}); TF32 matmul/cuDNN: "
                  f"{numerics.get('cuda.matmul.allow_tf32')}/{numerics.get('cudnn.allow_tf32')}"
                  + (f"; **PROTOCOL OVERRIDE** `{canonical_json(replay.get('protocol_override'))}`"
                     if replay.get("protocol_override") else ""),
                  (f"- Expert weights `{replay.get('expert_weights')}`: as loaded by transformers, w13 "
                   f"{loader.get('w13_bit_equal_before')} / {repair.get('expert_slices')} and w2 "
                   f"{loader.get('w2_bit_equal_before')} / {repair.get('expert_slices')} expert slices were bit-equal "
                   f"to the exact FP32-`amax` dequantization (max error / expert max: w13 "
                   f"{_fmt(loader.get('w13_max_abs_error_over_expert_max_before'), 5)}, w2 "
                   f"{_fmt(loader.get('w2_max_abs_error_over_expert_max_before'), 5)}); after the repair, re-read "
                   f"from the checkpoint: w13 {reread.get('w13_bit_equal')} / {repair.get('expert_slices')}, w2 "
                   f"{reread.get('w2_bit_equal')} / {repair.get('expert_slices')}") if repair else
                  f"- Expert weights `{replay.get('expert_weights') or 'native_loader'}`: no repair applied",
                  f"- Parity items replayed: {parity.get('n_items')} of {parity.get('n_expected')} "
                  f"(complete: {_fmt(parity.get('complete'))}, wall {parity.get('wall_seconds')} s)",
                  f"- Expert kernel: `{replay.get('experts_implementation')}`; `USE_HUB_KERNELS="
                  f"{replay.get('use_hub_kernels_env')}`; model.use_kernels: {replay.get('model_use_kernels')}",
                  f"- `use_cache` check: {cache.get('n_exact_match')} / {cache.get('n_items')} exact; first "
                  f"divergence index and top-1 margin (logits) per item: " + (", ".join(
                      f"{i.get('first_diff_index')}"
                      + (f" ({(i.get('divergence_margin') or {}).get('top1_minus_top2_logit'):.4f})"
                         if (i.get('divergence_margin') or {}).get('top1_minus_top2_logit') is not None else "")
                      for i in cache.get("items") or []) or "n/a")
                  + (f"; teacher-forced cached vs uncached logits: max |diff| over the top-20 tokens "
                     f"{cache.get('teacher_forced_max_abs_logit_diff_top_k'):.3g}, arg-max mismatches "
                     f"{cache.get('teacher_forced_argmax_mismatches')}"
                     if cache.get("teacher_forced_max_abs_logit_diff_top_k") is not None else ""),
                  f"- FP32 active-expert reference: {ref.get('n_items')} items, free-running greedy 64-token "
                  f"agreement {_fmt(ref.get('agreement'))}, exact items {ref.get('n_exact_items')}, "
                  f"teacher-forced agreement {_fmt(ref.get('teacher_forced_agreement'))}",
                  f"- Expert weights in the replayed model bit-equal to `quant_loader` dequantization: w13 "
                  f"{weights.get('w13_slices_bit_equal_native')} / {weights.get('expert_slices')}, w2 "
                  f"{weights.get('w2_slices_bit_equal_native')} / {weights.get('expert_slices')} expert slices; "
                  f"after emulating the loader's cast of the FP32 NVFP4 `amax` to BF16: w13 "
                  f"{weights.get('w13_slices_bit_equal_native_with_amax_cast')}, w2 "
                  f"{weights.get('w2_slices_bit_equal_native_with_amax_cast')}; max |native - exact| / expert max: "
                  f"w13 {_fmt(weights.get('w13_max_abs_error_over_expert_max'), 5)}, w2 "
                  f"{_fmt(weights.get('w2_max_abs_error_over_expert_max'), 5)}; by scheme "
                  f"`{canonical_json(weights.get('by_scheme'))}`",
                  f"- Simulated expert-input activation quantization vs native (informational): "
                  f"{_fmt(act.get('agreement_vs_native'))} over {act.get('n_items')} items", ""]
    native = preflight.get("native_weight_breakdown_gib") or {}
    packed = preflight.get("packed_path") or {}
    rtx = packed.get("rtx5090") or {}
    lines += ["## Preflight (W_base)", "",
              f"- GPU: {preflight.get('gpu_name')} ({_fmt(preflight.get('vram_total_gib'), 2)} GiB)",
              f"- Runtime path: `{preflight.get('runtime_path')}` (`"
              f"{(preflight.get('runtime') or {}).get('native_class')}`, transformers "
              f"{(preflight.get('runtime') or {}).get('transformers_version')}, `trust_remote_code="
              f"{(preflight.get('runtime') or {}).get('trust_remote_code')}`)",
              f"- `base_weights_gib` {_fmt(preflight.get('base_weights_gib'), 3)} (experts "
              f"{_fmt(native.get('expert_gib'), 3)}, other {_fmt(native.get('base_gib'), 3)}, embed "
              f"{_fmt(native.get('embed_gib'), 3)}, vision {_fmt(native.get('visual_gib'), 3)}), `unembed_gib` "
              f"{_fmt(preflight.get('unembed_gib'), 3)}, `mtp_gib` {_fmt(preflight.get('mtp_gib'), 3)} (on demand), "
              f"`sparse_delta_gib` {_fmt(preflight.get('sparse_delta_gib'), 3)}",
              f"- `kv_headroom_gib` {_fmt(preflight.get('kv_headroom_gib'), 3)} "
              f"({preflight.get('kv_headroom_source')}); required {preflight.get('required_headroom_gib')}; "
              f"ok: {_fmt(preflight.get('headroom_ok'))}",
              f"- `prefill_tok_s` {_fmt(preflight.get('prefill_tok_s'), 1)}, `decode_tok_s` "
              f"{_fmt(preflight.get('decode_tok_s'), 2)}",
              f"- Native (dequantized BF16) path fits an RTX 5090 with 4 GiB headroom: "
              f"{_fmt(preflight.get('native_path_fits_rtx5090'))}",
              f"- Packed path (from headers): base {_fmt(packed.get('base_weights_gib'), 3)} GiB + unembed "
              f"{_fmt(packed.get('unembed_gib'), 3)} GiB; projected RTX 5090 headroom "
              f"{_fmt(rtx.get('kv_headroom_gib'), 3)} GiB (ok: {_fmt(rtx.get('headroom_ok'))})", ""]
    if quant_report:
        lines += ["## Real quantized-shard verification", ""]
        for role, info in (quant_report.get("checkpoints") or {}).items():
            summary = info.get("summary") or {}
            lines.append(f"- {role} `{info.get('checkpoint')}`: NVFP4 layers {info.get('nvfp4_layers')}, MXFP8 layers "
                         f"{info.get('mxfp8_layers')}; summary `{canonical_json(summary)}`")
        lines.append("")
    if static_summary:
        experts = static_summary.get("stacked_experts") or {}
        lines += ["## M1 static summary (base -> target)", "",
                  f"- Tensors modified: {static_summary.get('tensors_modified')} / {static_summary.get('tensors_total')}"
                  f" ({_fmt(static_summary.get('sparse_delta_gib'), 3)} GiB of modified tensors)",
                  f"- Stacked expert slices modified: {experts.get('slices_modified')} / "
                  f"{experts.get('slices_checked')}; router weights modified: "
                  f"{static_summary.get('router_weights_modified')}; router biases modified: "
                  f"{static_summary.get('router_biases_modified')}",
                  f"- embed modified: {_fmt(static_summary.get('embed_modified'))}; unembed modified: "
                  f"{_fmt(static_summary.get('unembed_modified'))}; `mtp.safetensors` identical: "
                  f"{_fmt(static_summary.get('mtp_file_identical'))}", "",
                  "| Family | Modified / total |", "|---|---|"]
        lines += [f"| `{name}` | {stats['modified']} / {stats['total']} |"
                  for name, stats in (static_summary.get("modified_by_family") or {}).items()]
        lines.append("")
    for title, payload in extras.items():
        lines += [f"## {title}", "", "```json", json.dumps(payload, indent=2, sort_keys=True)[:6000], "```", ""]
    lines += ["---", UNTRUSTED_DATA_NOTICE, ""]
    return "\n".join(lines)


def _extra_summary(path: Path, keep: tuple[str, ...]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = read_json(path)
    except ValueError:
        return {"error": "unparseable JSON"}
    return {key: data[key] for key in keep if key in data} if isinstance(data, dict) else None


def cmd_finalize(args: argparse.Namespace) -> int:
    out = Path(args.out)
    manifest = read_json(out / "parity_manifest.json")
    if not verify_manifest_hash(manifest):
        raise SystemExit("parity manifest hash mismatch")
    replays = {role: read_json(out / f"replay_{role}.json") for role in ROLES if (out / f"replay_{role}.json").exists()}
    for role, replay in replays.items():
        if replay.get("manifest_sha256") != manifest["manifest_sha256"]:
            raise SystemExit(f"replay_{role}.json was produced with a different parity manifest")
    static_summary = read_json(out / "m1_static_summary.json") if (out / "m1_static_summary.json").exists() else None
    quant_report = read_json(out / "quant_format_report.json") if (out / "quant_format_report.json").exists() else None
    measurements = measurements_from_replays(manifest, replays)
    verdict = evaluate_m0_parity_verdict(**measurements)
    incomplete = [role for role in ROLES if not ((replays.get(role) or {}).get("parity") or {}).get("complete")]
    overridden = [role for role in ROLES if (replays.get(role) or {}).get("protocol_override")]
    if overridden:
        verdict["parity_verdict"], verdict["blocks_m2"] = PARITY_FAILED, True
        verdict["blocking_reasons"].append(
            f"replay ran with a protocol override (diagnostic ablation, not the pinned runtime) for: "
            f"{', '.join(overridden)}")
    if incomplete and verdict["parity_verdict"] != PARITY_FAILED:
        verdict["parity_verdict"], verdict["blocks_m2"] = PARITY_FAILED, True
    if incomplete:
        verdict["blocking_reasons"].append(f"parity replay incomplete or missing for: {', '.join(incomplete)}")
    preflight = build_preflight(manifest, replays, verdict, static_summary, quant_report, hardware=args.hardware)
    diagnostics = aggregate_diagnostics(manifest, replays)
    preflight["aggregate_diagnostics_informational"] = diagnostics
    write_json(out / "m0_preflight.json", preflight)
    extras = {}
    static_cli = _extra_summary(out / "static_cli_summary.json",
                                ("session_id", "profile_name", "tensors_total", "tensors_modified",
                                 "weight_stat_rows", "semantic_non_tensor_findings", "exit_code", "error"))
    if static_cli:
        extras["Wave 1 static diff CLI (sweep/forensics_static.py), cluster run"] = static_cli
    workstation = _extra_summary(out / "static_cli_summary_workstation.json",
                                 ("session_id", "profile_name", "tensors_total", "tensors_modified",
                                  "weight_stat_rows", "semantic_non_tensor_findings", "integrity_cert", "note"))
    if workstation:
        extras["Wave 1 static diff CLI (sweep/forensics_static.py), workstation run on the same pinned bytes"] = (
            workstation)
    environment = {path.name: path.read_text(encoding="utf-8").strip()
                   for pattern in ("gpu_*.txt", "env_*.txt", "manifest_check.txt") for path in sorted(out.glob(pattern))}
    if environment:
        extras["Cluster environment"] = environment
    recipe = _extra_summary(out / "recipe_mode_a.json",
                            ("status", "mode", "scale", "scale_source", "deltas", "fast_path", "matching_recipes",
                             "shard_sha256", "checksums", "reason", "delta_tensors", "publisher_receipt",
                             "adapter_receipt_schema", "seconds"))
    if recipe:
        extras["Mode A recipe check (explorer.forensics.adapters.recipe_audit)"] = recipe
    pins = {}
    for name in ("derisked", "zero_cool_mini"):
        local, cluster = out / f"fetch_manifest_local_{name}.json", out / f"fetch_manifest_cluster_{name}.json"
        if local.exists() and cluster.exists():
            pins[name] = compare_fetch_manifests(read_json(local), read_json(cluster))
    if pins:
        extras["Fetch pins: workstation vs cluster (sweep/forensics_fetch.py)"] = pins
        preflight["fetch_pin_crosscheck"] = pins
        write_json(out / "m0_preflight.json", preflight)
    report = render_report(manifest, replays, verdict, preflight, diagnostics, static_summary, quant_report, extras)
    notes = out / "run_notes.md"  # operator-written observations about this run, appended verbatim
    if notes.exists():
        marker = f"---\n{UNTRUSTED_DATA_NOTICE}\n"
        body = "## Run notes\n\n" + notes.read_text(encoding="utf-8").strip() + "\n\n"
        report = report.replace(marker, body + marker) if marker in report else report + "\n" + body
    (out / "m0_parity_report.md").write_text(report, encoding="utf-8")
    print(f"verdict: {verdict['parity_verdict']} (mode {verdict['mode']})")
    for reason in verdict["blocking_reasons"]:
        print(f"  blocking: {reason[:300]}")
    print(f"wrote {out / 'm0_preflight.json'} and {out / 'm0_parity_report.md'}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="M0-Runtime parity runner and verdict (Spec 03 §4.2)")
    sub = parser.add_subparsers(dest="command", required=True)

    manifest = sub.add_parser("manifest", help="pin parity_manifest.json from the published benchmark artifacts")
    manifest.add_argument("--base", required=True, help="base checkpoint snapshot directory")
    manifest.add_argument("--target", required=True, help="target checkpoint snapshot directory")
    manifest.add_argument("--out", required=True)
    manifest.add_argument("--benchmark-root", help=f"default: <target>/{DEFAULT_BENCHMARK_SUBDIR}")
    manifest.add_argument("--prompt-packs", help=f"default: <target>/{DEFAULT_PROMPT_PACK_SUBDIR}")
    manifest.add_argument("--base-results", default=DEFAULT_BASE_RESULTS)
    manifest.add_argument("--target-results", default=DEFAULT_TARGET_RESULTS)
    manifest.add_argument("--base-fetch-manifest")
    manifest.add_argument("--target-fetch-manifest")
    manifest.add_argument("--n-parity", type=int, default=60)
    manifest.add_argument("--quota", action="append", metavar="SUITE=N")
    manifest.add_argument("--max-new-tokens", action="append", metavar="SUITE=N")
    manifest.add_argument("--seed", default=DEFAULT_SEED)
    manifest.add_argument("--use-cache-items", type=int, default=5)
    manifest.add_argument("--ref-dequant-items", type=int, default=12)
    manifest.add_argument("--short-max-new-tokens", type=int, default=64)
    manifest.add_argument("--expert-weights", default=PINNED_EXPERT_WEIGHTS, choices=EXPERT_WEIGHT_MODES)
    manifest.add_argument("--compute-dtype", default=PINNED_COMPUTE_DTYPE, choices=COMPUTE_DTYPES)

    inspect = sub.add_parser("inspect-shards", help="verify real NVFP4/MXFP8 shards against quant_loader (CPU)")
    inspect.add_argument("--base")
    inspect.add_argument("--target")
    inspect.add_argument("--out", required=True)
    inspect.add_argument("--sample-experts", type=int, default=4)
    inspect.add_argument("--layers", help="comma-separated physical layers (default: all)")
    inspect.add_argument("--no-upstream", action="store_true", help="skip the transformers dequantize-op cross-check")
    inspect.add_argument("--skip-diff", action="store_true")

    recipe = sub.add_parser("recipe-check", help="Mode A recipe audit + publisher fold receipt (CPU)")
    recipe.add_argument("--base", required=True)
    recipe.add_argument("--target", required=True)
    recipe.add_argument("--out", required=True)
    recipe.add_argument("--deltas", help=f"default: <target>/{DEFAULT_DELTAS}")
    recipe.add_argument("--receipt", help="default: <target>/fold_receipt.json")
    recipe.add_argument("--weights-sha256", help="default: <target>/weights.sha256")
    recipe.add_argument("--scale", type=float, help="default: the receipt's scale")
    recipe.add_argument("--skip-rounding-loss", action="store_true")

    replay = sub.add_parser("replay", help="replay the pinned protocol on one checkpoint (GPU)")
    replay.add_argument("--role", required=True, choices=ROLES)
    replay.add_argument("--checkpoint", required=True)
    replay.add_argument("--manifest", required=True)
    replay.add_argument("--out", required=True)
    replay.add_argument("--benchmark-source", help="snapshot holding BENCHMARKS/ (default: --checkpoint)")
    replay.add_argument("--phases", default="preflight,use_cache,parity,reference,act_quant")
    replay.add_argument("--device")
    replay.add_argument("--limit", type=int, default=0, help="debug: replay only the first N pinned items")
    replay.add_argument("--parity-shard", metavar="K/N",
                        help="replay only every N-th pinned parity item starting at K (merge with `merge-parity`)")
    replay.add_argument("--extra-items-dir", action="append", metavar="DIR",
                        help="also treat parity items files found here (other shards' outputs) as already replayed")
    replay.add_argument("--short-limit", type=int, default=0,
                        help="debug: only the first N items of the use_cache / reference checks")
    replay.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    replay.add_argument("--expert-weights", choices=EXPERT_WEIGHT_MODES,
                        help="diagnostic ablation only: override the manifest pin (the replay is then not a gate result)")
    replay.add_argument("--compute-dtype", choices=COMPUTE_DTYPES,
                        help="diagnostic ablation only: override the manifest pin (the replay is then not a gate result)")
    replay.add_argument("--parity-path", choices=("native", "native_act_quant", "reference", "reference_act_quant"),
                        help="diagnostic only: run the parity items with simulated expert-input activation "
                             "quantization on the pinned runtime (native_act_quant) or on the packed FP32 "
                             "active-expert path (reference, reference_act_quant)")
    replay.add_argument("--items", metavar="SUITE/ID[,SUITE/ID...]",
                        help="diagnostic only: replay just these pinned parity items")

    merge = sub.add_parser("merge-parity", help="merge sharded parity items files into replay_<role>.json (CPU)")
    merge.add_argument("--out", required=True)
    merge.add_argument("--role", default="all", choices=ROLES + ("all",))

    finalize = sub.add_parser("finalize", help="evaluate the verdict; write m0_preflight.json + m0_parity_report.md")
    finalize.add_argument("--out", required=True)
    finalize.add_argument("--hardware", choices=("rtx5090", "h100", "h200"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return {"manifest": cmd_manifest, "inspect-shards": cmd_inspect, "recipe-check": cmd_recipe,
            "replay": cmd_replay, "merge-parity": cmd_merge, "finalize": cmd_finalize}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
