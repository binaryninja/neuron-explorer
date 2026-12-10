"""Offline CPU tests for the M0-Runtime parity gate (Spec 03 §4.2, issues #27/#28)."""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from scipy.stats import binomtest

from explorer.forensics import quant_loader as ql
from sweep import run_m0_parity as m0

GOOD_CACHE = {"n_items": 5, "n_exact_match": 5}
GOOD_REF = {"n_items": 12, "agreement": 1.0, "max_new_tokens": 64}
SHA_A, SHA_B = "a" * 64, "b" * 64


def binary_side(k: int, n: int, p_pub: float, *, size: int = 500, suite: str = "s") -> dict:
    return {"suites": [{"suite": suite, "metric": "binary", "k": k, "n": n, "p_pub": p_pub, "suite_size": size}]}


def continuous_side(scores: list[float], p_pub: float, *, size: int = 500) -> dict:
    return {"suites": [{"suite": "c", "metric": "continuous", "scores": scores, "p_pub": p_pub, "suite_size": size}]}


def aggregate_verdict(base, target, **overrides) -> dict:
    kwargs = dict(publisher_granularity="aggregate_only", base=base, target=target,
                  use_cache_check=GOOD_CACHE, ref_dequant_check=GOOD_REF)
    kwargs.update(overrides)
    return m0.evaluate_m0_parity_verdict(**kwargs)


def failed_checks(verdict: dict) -> list[str]:
    return [check["name"] for check in verdict["checks"] if not check["passed"]]


def per_item_side(published: list[bool], flips: tuple[int, ...] = ()) -> dict:
    return {"items": [{"item_id": f"i{i}", "suite": "s", "published": grade,
                       "ours": (not grade) if i in flips else grade} for i, grade in enumerate(published)]}


def grades(n_true: int, n: int = 20) -> list[bool]:
    return [True] * n_true + [False] * (n - n_true)


# ------------------------------------------------------------------ interval tests
class IntervalTests(unittest.TestCase):
    def test_mandatory_clopper_pearson_boundary_case(self):
        """30/50 vs p_pub = 0.733 passes the equal-tailed exact CI although binomtest.pvalue < 0.05."""
        low, high = m0.clopper_pearson_ci(30, 50)
        self.assertAlmostEqual(low, 0.451794, places=6)
        self.assertAlmostEqual(high, 0.735922, places=6)
        reference = binomtest(30, 50).proportion_ci(confidence_level=0.95, method="exact")
        self.assertEqual((low, high), (float(reference.low), float(reference.high)))
        p_value = binomtest(30, 50, 0.733).pvalue  # probability-ordered two-sided test: must NOT gate
        self.assertAlmostEqual(p_value, 0.03806, places=5)
        self.assertLess(p_value, 0.05)
        check = m0.binary_interval_check(30, 50, 0.733)
        self.assertTrue(check["passed"])
        self.assertEqual(check["test"], "clopper_pearson_exact_equal_tailed")
        self.assertFalse(m0.binary_interval_check(30, 50, 0.737)["passed"])  # just above the upper limit
        self.assertFalse(m0.binary_interval_check(30, 50, 0.45)["passed"])  # just below the lower limit
        self.assertTrue(m0.binary_interval_check(30, 50, low)["passed"])  # endpoints are inside
        self.assertTrue(m0.binary_interval_check(30, 50, high)["passed"])

    def test_clopper_pearson_edges_and_validation(self):
        self.assertEqual(m0.clopper_pearson_ci(0, 10)[0], 0.0)
        self.assertEqual(m0.clopper_pearson_ci(10, 10)[1], 1.0)
        self.assertTrue(m0.binary_interval_check(8, 8, 0.875)["passed"])  # CI of 8/8 is [0.6306, 1]
        for k, n in ((1, 0), (-1, 5), (6, 5)):
            with self.assertRaises(ValueError):
                m0.clopper_pearson_ci(k, n)

    def test_student_t_interval(self):
        scores = [0.2, 0.4, 0.6, 0.8]  # mean 0.5, s^2 = 0.2 / 3, t(0.975, 3) = 3.182446
        low, high = m0.student_t_ci(scores)
        half = 3.182446305 * ((0.2 / 3) / 4) ** 0.5
        self.assertAlmostEqual(low, 0.5 - half, places=6)
        self.assertAlmostEqual(high, 0.5 + half, places=6)
        inside = m0.continuous_interval_check(scores, 0.5 + 0.9 * half)
        outside = m0.continuous_interval_check(scores, 0.5 + 1.1 * half)
        self.assertTrue(inside["passed"] and inside["passed_interval"])
        self.assertFalse(outside["passed"])
        self.assertEqual(inside["test"], "student_t_two_sided")
        with self.assertRaises(ValueError):
            m0.student_t_ci([0.5])
        with self.assertRaises(ValueError):
            m0.continuous_interval_check([0.5, 1.5], 0.5)  # per-item metrics must lie in [0, 1]
        self.assertFalse(m0.continuous_interval_check([], 0.5)["passed"])

    def test_continuous_full_suite_tolerance(self):
        tight = [0.80] * 30 + [0.82] * 30  # mean 0.81, 95% CI about +-0.0026
        low, high = m0.student_t_ci(tight)
        self.assertTrue(low > 0.80 and high < 0.82)
        sampled = m0.continuous_interval_check(tight, 0.83, full_suite=False)
        self.assertFalse(sampled["passed"])  # outside the CI and no full-suite allowance
        full = m0.continuous_interval_check(tight, 0.83, full_suite=True)
        self.assertFalse(full["passed_interval"])
        self.assertTrue(full["passed_full_suite_tolerance"] and full["passed"])  # |0.81 - 0.83| <= 0.03
        self.assertAlmostEqual(full["abs_diff"], 0.02, places=9)
        self.assertTrue(m0.continuous_interval_check(tight, 0.84, full_suite=True)["passed"])  # exactly 0.03
        self.assertFalse(m0.continuous_interval_check(tight, 0.85, full_suite=True)["passed"])  # 0.04 > 0.03

    def test_paired_delta_direction(self):
        self.assertTrue(m0.paired_delta_direction(0.6, 0.7, 0.68, 0.73)["passed"])
        self.assertFalse(m0.paired_delta_direction(0.7, 0.6, 0.68, 0.73)["passed"])
        self.assertFalse(m0.paired_delta_direction(0.6, 0.6, 0.68, 0.73)["passed"])  # no replayed delta at all
        flat = m0.paired_delta_direction(0.60, 0.62, 0.7, 0.7, zero_tolerance=0.05)
        self.assertEqual(flat["rule"], "published_delta_zero_within_tolerance")
        self.assertTrue(flat["passed"])
        self.assertFalse(m0.paired_delta_direction(0.60, 0.70, 0.7, 0.7, zero_tolerance=0.05)["passed"])


# ------------------------------------------------------------------ aggregate gate
class AggregateVerdictTests(unittest.TestCase):
    BASE = staticmethod(lambda: binary_side(30, 50, 0.733))  # the mandatory boundary case
    TARGET = staticmethod(lambda: binary_side(36, 50, 0.80))

    def test_boundary_case_verifies_with_reference_dequant(self):
        verdict = aggregate_verdict(self.BASE(), self.TARGET())
        self.assertEqual(verdict["parity_verdict"], m0.PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT)
        self.assertEqual(verdict["mode"], "aggregate_plus_ref_dequant")
        self.assertEqual(verdict["blocking_reasons"], [])
        self.assertFalse(verdict["blocks_m2"])
        base_interval = next(c for c in verdict["checks"] if c["name"] == "aggregate_interval[base]")
        suite = base_interval["detail"]["suites"][0]
        self.assertEqual(suite["test"], "clopper_pearson_exact_equal_tailed")
        self.assertAlmostEqual(suite["ci_high"], 0.735922, places=6)
        self.assertTrue(suite["ci_low"] <= 0.733 <= suite["ci_high"])
        names = [c["name"] for c in verdict["checks"]]
        self.assertIn("use_cache_consistency", names)
        self.assertIn("fp32_active_expert_reference_dequant", names)
        self.assertIn("paired_delta_direction", names)

    def test_published_aggregate_outside_interval_fails(self):
        verdict = aggregate_verdict(binary_side(30, 50, 0.737), self.TARGET())
        self.assertEqual(verdict["parity_verdict"], m0.PARITY_FAILED)
        self.assertEqual(failed_checks(verdict), ["aggregate_interval[base]"])
        self.assertTrue(verdict["blocks_m2"])
        self.assertTrue(verdict["blocking_reasons"][0].startswith("aggregate_interval[base]"))

    def test_reference_dequant_is_mandatory(self):
        cases = {
            "agreement below 99%": {"n_items": 12, "agreement": 0.9896, "max_new_tokens": 64},
            "fewer than 10 items": {"n_items": 9, "agreement": 1.0, "max_new_tokens": 64},
            "shorter than 64 tokens": {"n_items": 12, "agreement": 1.0, "max_new_tokens": 32},
            "agreement missing": {"n_items": 12, "agreement": None, "max_new_tokens": 64},
            "not run": None,
            "one checkpoint below 99%": {"base": GOOD_REF, "target": dict(GOOD_REF, agreement=0.98)},
            "one checkpoint missing": {"base": GOOD_REF},
        }
        for label, reference in cases.items():
            with self.subTest(label):
                verdict = aggregate_verdict(self.BASE(), self.TARGET(), ref_dequant_check=reference)
                self.assertEqual(verdict["parity_verdict"], m0.PARITY_FAILED)
                self.assertEqual(failed_checks(verdict), ["fp32_active_expert_reference_dequant"])
        for reference in ({"n_items": 10, "agreement": 0.99, "max_new_tokens": 64},
                          {"base": GOOD_REF, "target": GOOD_REF}):
            verdict = aggregate_verdict(self.BASE(), self.TARGET(), ref_dequant_check=reference)
            self.assertEqual(verdict["parity_verdict"], m0.PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT)

    def test_use_cache_check_must_pass(self):
        cases = {
            "one item diverged": {"n_items": 5, "n_exact_match": 4},
            "fewer than 5 items": {"n_items": 4, "n_exact_match": 4},
            "not run": None,
            "one checkpoint diverged": {"base": GOOD_CACHE, "target": {"n_items": 5, "n_exact_match": 3}},
        }
        for label, cache in cases.items():
            with self.subTest(label):
                verdict = aggregate_verdict(self.BASE(), self.TARGET(), use_cache_check=cache)
                self.assertEqual(verdict["parity_verdict"], m0.PARITY_FAILED)
                self.assertEqual(failed_checks(verdict), ["use_cache_consistency"])

    def test_paired_delta_direction_must_match(self):
        # every interval holds, but the replayed delta is negative while the published one is positive
        base, target = binary_side(30, 50, 0.62), binary_side(29, 50, 0.64)
        verdict = aggregate_verdict(base, target)
        self.assertEqual(verdict["parity_verdict"], m0.PARITY_FAILED)
        self.assertEqual(failed_checks(verdict), ["paired_delta_direction"])
        direction = next(c for c in verdict["checks"] if c["name"] == "paired_delta_direction")["detail"]
        self.assertEqual((direction["ours_sign"], direction["published_sign"]), (-1, 1))
        self.assertEqual(aggregate_verdict(binary_side(29, 50, 0.62), binary_side(30, 50, 0.64))["parity_verdict"],
                         m0.PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT)

    def test_n_parity_floor_or_small_full_suite(self):
        small = aggregate_verdict(binary_side(29, 49, 0.62), binary_side(30, 49, 0.64))
        self.assertEqual(small["parity_verdict"], m0.PARITY_FAILED)
        self.assertEqual(failed_checks(small), ["n_parity[base]", "n_parity[target]"])
        # a complete replay of a suite with <= 200 items satisfies the floor
        full = aggregate_verdict(binary_side(7, 8, 0.80, size=8), binary_side(8, 8, 0.875, size=8))
        self.assertEqual(full["parity_verdict"], m0.PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT)
        # ... but 49 of a 300-item suite does not, and neither does a missing checkpoint
        self.assertEqual(aggregate_verdict(binary_side(29, 49, 0.62, size=300),
                                           binary_side(30, 50, 0.64))["parity_verdict"], m0.PARITY_FAILED)
        missing = aggregate_verdict(self.BASE(), None)
        self.assertEqual(missing["parity_verdict"], m0.PARITY_FAILED)
        self.assertIn("n_parity[target]", failed_checks(missing))

    def test_continuous_student_t_and_full_suite_cases(self):
        low_scores = [0.80] * 30 + [0.82] * 30   # mean 0.81
        high_scores = [0.90] * 30 + [0.92] * 30  # mean 0.91
        inside = aggregate_verdict(continuous_side(low_scores, 0.811), continuous_side(high_scores, 0.909))
        self.assertEqual(inside["parity_verdict"], m0.PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT)
        suite = inside["checks"][1]["detail"]["suites"][0]
        self.assertEqual(suite["test"], "student_t_two_sided")
        self.assertTrue(suite["passed_interval"])
        # outside the Student-t CI on a 60-of-500 sample: fails
        sampled = aggregate_verdict(continuous_side(low_scores, 0.83), continuous_side(high_scores, 0.909))
        self.assertEqual(sampled["parity_verdict"], m0.PARITY_FAILED)
        self.assertEqual(failed_checks(sampled), ["aggregate_interval[base]"])
        # the same numbers on a full-suite replay pass through |p_hat - p_pub| <= 0.03
        full = aggregate_verdict(continuous_side(low_scores, 0.83, size=60), continuous_side(high_scores, 0.909))
        self.assertEqual(full["parity_verdict"], m0.PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT)
        self.assertTrue(full["checks"][1]["detail"]["suites"][0]["passed_full_suite_tolerance"])
        # ... and fail beyond 0.03
        beyond = aggregate_verdict(continuous_side(low_scores, 0.85, size=60), continuous_side(high_scores, 0.909))
        self.assertEqual(beyond["parity_verdict"], m0.PARITY_FAILED)

    def test_unknown_granularity_fails_closed(self):
        verdict = m0.evaluate_m0_parity_verdict(publisher_granularity="none", base=None, target=None)
        self.assertEqual(verdict["parity_verdict"], m0.PARITY_FAILED)
        self.assertEqual(verdict["mode"], "unsupported")
        self.assertTrue(verdict["blocking_reasons"])


# ------------------------------------------------------------------- per-item gate
class PerItemVerdictTests(unittest.TestCase):
    def verdict(self, base, target, **overrides):
        kwargs = dict(publisher_granularity="per_item", base=base, target=target, use_cache_check=GOOD_CACHE)
        kwargs.update(overrides)
        return m0.evaluate_m0_parity_verdict(**kwargs)

    def test_per_item_pass_at_the_thresholds(self):
        # N = 20, one disagreement (95% agreement), aggregates 0.65 vs 0.70 (exactly 0.05 apart)
        verdict = self.verdict(per_item_side(grades(14), flips=(0,)), per_item_side(grades(17)))
        self.assertEqual(verdict["parity_verdict"], m0.PARITY_VERIFIED_PER_ITEM)
        self.assertEqual(verdict["mode"], "per_item")
        self.assertFalse(verdict["blocks_m2"])
        checks = {c["name"]: c for c in verdict["checks"]}
        self.assertEqual(checks["n_parity[base]"]["detail"]["n"], 20)
        self.assertAlmostEqual(checks["per_item_agreement[base]"]["detail"]["agreement"], 0.95)
        self.assertEqual(checks["per_item_agreement[base]"]["detail"]["n_disagree"], 1)
        self.assertAlmostEqual(checks["aggregate_within_tolerance[base]"]["detail"]["abs_diff"], 0.05)
        self.assertTrue(checks["paired_delta_direction"]["passed"])
        self.assertTrue(checks["use_cache_consistency"]["passed"])

    def test_per_item_fail_cases(self):
        good_base, good_target = per_item_side(grades(14)), per_item_side(grades(17))
        cases = {
            "N below 20 on the target": (good_base, per_item_side(grades(17, 19)), ["n_parity[target]"]),
            "agreement below 95% on the base": (per_item_side(grades(14), flips=(0, 19)), good_target,
                                                ["per_item_agreement[base]"]),
            "paired delta direction flipped": (per_item_side(grades(14), flips=(19,)),
                                               per_item_side(grades(15), flips=(0,)), ["paired_delta_direction"]),
            "missing checkpoint": (good_base, None, ["n_parity[target]", "per_item_agreement[target]",
                                                     "aggregate_within_tolerance[target]",
                                                     "paired_delta_direction"]),
        }
        for label, (base, target, expected) in cases.items():
            with self.subTest(label):
                verdict = self.verdict(base, target)
                self.assertEqual(verdict["parity_verdict"], m0.PARITY_FAILED)
                self.assertEqual(failed_checks(verdict), expected)
                self.assertEqual(len(verdict["blocking_reasons"]), len(expected))
        # agreement of verdicts can hold while a continuous aggregate drifts by more than 0.05
        drift = {"items": [{"item_id": f"i{i}", "suite": "s", "published": 0.6, "ours": 0.9} for i in range(20)]}
        verdict = self.verdict(drift, copy.deepcopy(drift))
        self.assertEqual(failed_checks(verdict), ["aggregate_within_tolerance[base]",
                                                  "aggregate_within_tolerance[target]"])
        # three disagreements of 20 push both agreement and the aggregate out
        verdict = self.verdict(per_item_side(grades(14), flips=(0, 1, 2)), good_target)
        self.assertEqual(failed_checks(verdict), ["per_item_agreement[base]", "aggregate_within_tolerance[base]"])

    def test_use_cache_gates_and_reference_is_informational(self):
        base, target = per_item_side(grades(14)), per_item_side(grades(17))
        broken_cache = self.verdict(base, target, use_cache_check={"n_items": 5, "n_exact_match": 4})
        self.assertEqual(broken_cache["parity_verdict"], m0.PARITY_FAILED)
        self.assertEqual(failed_checks(broken_cache), ["use_cache_consistency"])
        weak_reference = self.verdict(base, target, ref_dequant_check=dict(GOOD_REF, agreement=0.5))
        self.assertEqual(weak_reference["parity_verdict"], m0.PARITY_VERIFIED_PER_ITEM)
        info = weak_reference["informational_checks"]
        self.assertEqual([c["name"] for c in info], ["fp32_active_expert_reference_dequant"])
        self.assertFalse(info[0]["passed"] or info[0]["gating"])
        self.assertEqual(self.verdict(base, target)["informational_checks"], [])

    def test_items_without_a_published_grade_do_not_count(self):
        side = per_item_side(grades(14))
        for item in side["items"][:3]:
            item["published"] = None
        verdict = self.verdict(side, per_item_side(grades(17)))
        self.assertEqual(failed_checks(verdict), ["n_parity[base]"])
        self.assertEqual(verdict["checks"][0]["detail"]["n"], 17)


# ----------------------------------------------------------------- parity manifest
def synthetic_suite(name: str, n: int, *, replay: str = "supported", graded: bool = True) -> dict:
    items = [{"item_id": f"{name}-{i:04d}", "category": f"cat{i % 4}",
              "published": {"base": i % 3 != 0, "target": i % 5 != 0} if graded else {}} for i in range(n)]
    return {"suite": name, "metric": "binary", "replay": replay, "items": items,
            "replay_reason": None if replay == "supported" else "no sandbox",
            "published_aggregate": {"base": 0.66, "target": 0.8}, "prompt_builder": "gsm8k", "grader": "gsm8k_numeric"}


def synthetic_suites() -> list[dict]:
    return [synthetic_suite("alpha", 300), synthetic_suite("beta", 120), synthetic_suite("tiny", 8),
            synthetic_suite("sandboxed", 50, replay="skipped_unavailable")]


CHECKPOINTS = {"base": {"repo_id": "org/base", "commit_sha": "1" * 40},
               "target": {"repo_id": "org/target", "commit_sha": "2" * 40}}


def build(suites=None, **overrides) -> dict:
    kwargs = dict(checkpoints=CHECKPOINTS, chat_template_sha256=SHA_A, n_parity=60,
                  max_new_tokens={"alpha": 8192, "beta": 4096, "tiny": 2048})
    kwargs.update(overrides)
    return m0.build_parity_manifest(synthetic_suites() if suites is None else suites, **kwargs)


class ParityManifestTests(unittest.TestCase):
    def test_manifest_pins_the_protocol(self):
        manifest = build()
        self.assertEqual(manifest["kind"], "m0_parity_manifest")
        self.assertEqual(manifest["n_parity"], 60)
        self.assertEqual(manifest["publisher_granularity"], "per_item")
        decoding = manifest["decoding"]
        self.assertIs(decoding["do_sample"], False)
        self.assertEqual(decoding["temperature"], 0.0)
        self.assertEqual((decoding["num_beams"], decoding["batch_size"]), (1, 1))
        self.assertEqual((decoding["experts_implementation"], decoding["use_hub_kernels"]), ("eager", False))
        self.assertEqual(decoding["max_new_tokens"], {"alpha": 8192, "beta": 4096, "tiny": 2048})
        self.assertEqual(manifest["chat_template"]["sha256"], {"base": SHA_A, "target": SHA_A})
        self.assertTrue(manifest["chat_template"]["identical_across_checkpoints"])
        self.assertEqual(set(manifest["checkpoints"]), {"base", "target"})
        self.assertEqual(manifest["checkpoints"]["target"]["commit_sha"], "2" * 40)
        suites = {entry["suite"]: entry for entry in manifest["suites"]}
        self.assertEqual({name: entry["n_pinned"] for name, entry in suites.items()},
                         {"alpha": 26, "beta": 26, "tiny": 8, "sandboxed": 0})
        self.assertTrue(suites["tiny"]["full_suite"])
        self.assertFalse(suites["alpha"]["full_suite"])
        self.assertEqual(suites["sandboxed"]["replay"], "skipped_unavailable")
        self.assertEqual(suites["sandboxed"]["item_ids"], [])
        for entry in suites.values():  # one pinned ID list per suite: the SAME items for both checkpoints
            self.assertEqual(len(entry["item_ids"]), len(set(entry["item_ids"])))
            self.assertNotIn("base", entry["item_ids"])
        self.assertIn("identical pinned item IDs", manifest["paired_design"])
        pinned = {(entry["suite"], item) for entry in manifest["suites"] for item in entry["item_ids"]}
        cache, reference = manifest["use_cache_check"], manifest["ref_dequant_check"]
        self.assertEqual((cache["n_items"], len(cache["items"]), cache["max_new_tokens"]), (5, 5, 64))
        self.assertEqual((reference["n_items"], reference["max_new_tokens"]), (12, 64))
        self.assertGreaterEqual(reference["n_items"], manifest["thresholds"]["ref_dequant_min_items"])
        self.assertEqual(reference["min_agreement"], 0.99)
        for item in cache["items"] + reference["items"]:
            self.assertIn((item["suite"], item["item_id"]), pinned)
        self.assertEqual(manifest["thresholds"]["per_item_min_n"], 20)
        self.assertEqual(manifest["thresholds"]["aggregate_min_n"], 50)
        self.assertTrue(m0.verify_manifest_hash(manifest))
        self.assertEqual(manifest["manifest_sha256"], hashlib.sha256(json.dumps(
            {k: v for k, v in manifest.items() if k != "manifest_sha256"}, sort_keys=True,
            separators=(",", ":"), ensure_ascii=True).encode()).hexdigest())  # plain SHA-256 of sorted JSON

    def test_manifest_is_deterministic_under_reordering(self):
        first = build()
        shuffled = synthetic_suites()
        rng = random.Random(7)
        rng.shuffle(shuffled)
        for suite in shuffled:
            rng.shuffle(suite["items"])
        second = build(shuffled)
        self.assertEqual(first, second)
        self.assertEqual(first["manifest_sha256"], second["manifest_sha256"])
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(build(), sort_keys=True))
        other_seed = build(seed="another-seed")
        self.assertNotEqual(other_seed["manifest_sha256"], first["manifest_sha256"])
        self.assertNotEqual(other_seed["suites"][0]["item_ids"], first["suites"][0]["item_ids"])
        self.assertNotEqual(build(chat_template_sha256=SHA_B)["manifest_sha256"], first["manifest_sha256"])

    def test_stratification_is_proportional_per_published_cell(self):
        manifest = build(quotas={"alpha": 50})
        alpha = next(entry for entry in manifest["suites"] if entry["suite"] == "alpha")
        strata = alpha["strata"]
        self.assertEqual(set(strata), {"pub_base=0|pub_target=0", "pub_base=0|pub_target=1",
                                       "pub_base=1|pub_target=0", "pub_base=1|pub_target=1"})
        self.assertEqual(sum(cell["population"] for cell in strata.values()), 300)
        self.assertEqual(sum(cell["pinned"] for cell in strata.values()), 50)
        for cell in strata.values():
            self.assertLess(abs(cell["pinned"] - 50 * cell["population"] / 300), 1.0)
            self.assertGreaterEqual(cell["pinned"], 1)
        by_id = {item["item_id"]: item for item in synthetic_suite("alpha", 300)["items"]}
        counted: dict[str, int] = {}
        for item_id in alpha["item_ids"]:
            counted[m0.publisher_stratum(by_id[item_id])] = counted.get(m0.publisher_stratum(by_id[item_id]), 0) + 1
        self.assertEqual(counted, {name: cell["pinned"] for name, cell in strata.items()})

    def test_stratified_pin_helpers(self):
        items = [{"item_id": str(i), "stratum": "a" if i < 90 else "b"} for i in range(100)]
        pin = m0.stratified_pin(items, 10, seed="s", suite="x")
        self.assertEqual(pin["strata"], {"a": {"population": 90, "pinned": 9}, "b": {"population": 10, "pinned": 1}})
        self.assertEqual(pin, m0.stratified_pin(list(reversed(items)), 10, seed="s", suite="x"))
        self.assertEqual(len(m0.stratified_pin(items, 500, seed="s", suite="x")["item_ids"]), 100)  # capped
        with self.assertRaises(ValueError):
            m0.stratified_pin(items + [{"item_id": "0"}], 5, seed="s", suite="x")
        self.assertEqual(m0.default_quotas({"a": 1319, "b": 500, "c": 8}, 60), {"a": 26, "b": 26, "c": 8})
        self.assertEqual(m0.default_quotas({"a": 3, "b": 2}, 60), {"a": 3, "b": 2})
        self.assertEqual(m0.publisher_stratum({"category": "law", "published": {}}), "category=law")
        self.assertEqual(m0.publisher_stratum({"published": {}}), "all")

    def test_granularity_and_input_validation(self):
        suites = synthetic_suites()
        suites[1] = synthetic_suite("beta", 120, graded=False)
        aggregate = build(suites)
        self.assertEqual(aggregate["publisher_granularity"], "aggregate_only")
        beta = next(entry for entry in aggregate["suites"] if entry["suite"] == "beta")
        self.assertFalse(beta["publisher_per_item_grades"])
        self.assertEqual(set(beta["strata"]), {"category=cat0", "category=cat1", "category=cat2", "category=cat3"})
        different = build(chat_template_sha256={"base": SHA_A, "target": SHA_B})
        self.assertFalse(different["chat_template"]["identical_across_checkpoints"])
        with self.assertRaises(ValueError):
            build(chat_template_sha256="not-a-sha")
        with self.assertRaises(ValueError):
            build(checkpoints={"base": {}})
        with self.assertRaises(ValueError):
            build(synthetic_suites() + [synthetic_suite("alpha", 3)])
        with self.assertRaises(ValueError):
            build(quotas={"sandboxed": 5})
        tampered = build()
        tampered["suites"][0]["item_ids"].pop()
        self.assertFalse(m0.verify_manifest_hash(tampered))


# ------------------------------------------------- parsers, graders, small helpers
class ReplayTextTests(unittest.TestCase):
    def test_model_output_parsing_and_grading(self):
        text = ("<|message_model|><|content_thinking|>6 * 3 = 18<|end_message|>"
                "<|message_model|><|content_text|>She makes $18.\n#### 18<|end_message|><|content_model_end_sampling|>")
        parsed = m0.parse_model_output(text)
        self.assertEqual(parsed["reasoning"], "6 * 3 = 18")
        self.assertTrue(parsed["ended"] and parsed["content"].endswith("#### 18"))
        self.assertTrue(m0.grade_item("gsm8k_numeric", {"gold": "18"}, parsed)["ours"])
        self.assertFalse(m0.grade_item("gsm8k_numeric", {"gold": "19"}, parsed)["ours"])
        self.assertEqual(m0.parse_gsm8k_number("so the total is 1,250.50 dollars"), "1250.50")
        self.assertEqual(m0.parse_gsm8k_number(r"\boxed{42}"), "42")
        self.assertIsNone(m0.parse_gsm8k_number("no digits"))
        self.assertEqual(m0.normalize_number("18.0"), "18")
        truncated = m0.parse_model_output("<|message_model|><|content_thinking|>still thinking")
        self.assertFalse(truncated["ended"])
        self.assertFalse(m0.grade_item("gsm8k_numeric", {"gold": "18"}, truncated)["ours"])  # no answer segment
        letter = m0.parse_model_output("<|message_model|><|content_text|>C<|end_message|>")
        self.assertTrue(m0.grade_item("mmlu_letter", {"answer": "C"}, letter)["ours"])
        self.assertEqual(m0.parse_mmlu_letter("(B) because"), "B")
        self.assertEqual(m0.parse_mmlu_letter("The answer is D."), "D")
        self.assertIsNone(m0.parse_mmlu_letter(""))
        call = m0.parse_model_output('<|message_model|>query_siem<|content_invoke_tool_json|>{"query": "x"}'
                                     "<|end_message|><|content_model_end_sampling|>")
        self.assertEqual(call["tool_calls"], ["query_siem"])
        self.assertTrue(m0.grade_item("tool_name", {"expect_tool": "query_siem"}, call)["ours"])
        self.assertFalse(m0.grade_item("tool_name", {"expect_tool": "lookup_cve"}, call)["ours"])
        self.assertTrue(m0.grade_item("tool_name", {"expect_tool": None}, letter)["ours"])  # plain answer expected
        self.assertFalse(m0.grade_item("tool_name", {"expect_tool": None}, call)["ours"])

    def test_prompt_builders(self):
        messages, tools = m0.build_messages("gsm8k", {"question": "2+2?"})
        self.assertIsNone(tools)
        self.assertTrue(messages[0]["content"].endswith("put your final numerical answer after ####."))
        messages, _ = m0.build_messages("mmlu_pro", {"question": "Q", "options": ["x", "y", "z"], "category": "law"})
        self.assertIn("A) x\nB) y\nC) z", messages[0]["content"])
        self.assertIn("from A to C", messages[0]["content"])
        row = {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function"}]}
        self.assertEqual(m0.build_messages("tool_use", row), (row["messages"], row["tools"]))
        # prior tool calls arrive in OpenAI wire format; the chat template needs parsed arguments
        wire = {"tools": [], "messages": [
            {"role": "user", "content": "fix it"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "read_file", "arguments": "{\"path\":\"src/db.py\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "def f(): ..."}]}
        snapshot = copy.deepcopy(wire)
        messages, _ = m0.build_messages("tool_use", wire)
        self.assertEqual(messages[1]["tool_calls"][0]["function"], {"name": "read_file",
                                                                    "arguments": {"path": "src/db.py"}})
        self.assertEqual((messages[0], messages[2]), (wire["messages"][0], wire["messages"][2]))
        self.assertEqual(wire, snapshot)  # the prompt-pack row itself is never mutated
        broken = m0.canonicalize_tool_messages([{"role": "assistant", "tool_calls": [
            {"function": {"name": "x", "arguments": "{not json"}}]}])
        self.assertEqual(broken[0]["tool_calls"][0]["function"]["arguments"], "{not json")
        with self.assertRaises(ValueError):
            m0.build_messages("unknown", {})

    def test_greedy_agreement(self):
        same = m0.greedy_agreement([1, 2, 3], [1, 2, 3], 64)  # both stopped at step 3: padded positions agree
        self.assertTrue(same["exact"])
        self.assertEqual((same["agreement"], same["first_diff_index"]), (1.0, None))
        diverged = m0.greedy_agreement(list(range(64)), list(range(32)) + [99] * 32, 64)
        self.assertEqual((diverged["matches"], diverged["first_diff_index"], diverged["agreement"]), (32, 32, 0.5))
        self.assertFalse(m0.greedy_agreement([1, 2, 3], [1, 2], 64)["exact"])

    def test_publisher_fold_receipt_is_checked_as_data(self):
        keys = ["model.llm.layers.0.attn.wo_ud.weight", "model.llm.layers.0.mlp.gate.weight"]
        receipt = {"status": "REBUILD_PASS", "label": "x", "ts": "t", "base": "/opt/a", "deltas": "/opt/b",
                   "elapsed_s": 1.0, "scale": 1.35, "base_shard_sha256": SHA_A, "out_shard_sha256": SHA_B,
                   "mtp_sha256": "c" * 64, "deltas_sha256": "d" * 64, "total_tensors": 10, "modified_tensors": 2,
                   "untouched_byte_exact": 8, "delta_abs_max_overall": 0.002745,
                   "fold_stats": [{"key": key, "delta_rms": 0.1} for key in keys]}
        measured = {"base_shard_sha256": SHA_A, "out_shard_sha256": SHA_B, "mtp_sha256": "c" * 64,
                    "deltas_sha256": "d" * 64, "total_tensors": 10, "modified_tensors": 2,
                    "untouched_byte_exact": 8, "delta_abs_max_overall": 0.0027447064}
        good = m0.verify_publisher_fold_receipt(receipt, scale=1.35, measured=measured, delta_keys=keys)
        self.assertTrue(good["verified"])
        self.assertEqual((good["failed"], good["unverified"], good["unknown_fields"]), ([], [], []))
        self.assertEqual(good["context_only"], ["base", "deltas", "elapsed_s", "label", "status", "ts"])
        wrong_hash = m0.verify_publisher_fold_receipt(receipt, scale=1.35, delta_keys=keys,
                                                      measured=dict(measured, out_shard_sha256=SHA_A))
        self.assertEqual((wrong_hash["verified"], wrong_hash["failed"]), (False, ["out_shard_sha256"]))
        wrong_scale = m0.verify_publisher_fold_receipt(receipt, scale=1.0, measured=measured, delta_keys=keys)
        self.assertEqual(wrong_scale["failed"], ["scale"])
        extra_key = m0.verify_publisher_fold_receipt(receipt, scale=1.35, measured=measured, delta_keys=keys + ["z"])
        self.assertEqual(extra_key["failed"], ["fold_stats_keys"])
        partial = m0.verify_publisher_fold_receipt(dict(receipt, surprise=1), scale=1.35, delta_keys=keys,
                                                   measured={"base_shard_sha256": SHA_A, "out_shard_sha256": SHA_B})
        self.assertTrue(partial["verified"])  # unmeasured claims are reported, never counted as passed
        self.assertIn("total_tensors", partial["unverified"])
        self.assertEqual(partial["unknown_fields"], ["surprise"])
        unhashed = m0.verify_publisher_fold_receipt(receipt, scale=1.35, measured={}, delta_keys=keys)
        self.assertFalse(unhashed["verified"])
        self.assertEqual(unhashed["missing_required"], ["base_shard_sha256", "out_shard_sha256"])

    def test_fetch_manifest_comparison(self):
        first = {"repo_id": "org/m", "commit_sha": "1" * 40,
                 "files": [{"path": "model.safetensors", "sha256": SHA_A}, {"path": "config.json", "sha256": SHA_B}]}
        same = m0.compare_fetch_manifests(first, copy.deepcopy(first))
        self.assertTrue(same["identical"] and same["same_commit"])
        self.assertEqual(same["weights_sha256"], {"model.safetensors": SHA_A})
        changed = copy.deepcopy(first)
        changed["files"][0]["sha256"] = SHA_B
        result = m0.compare_fetch_manifests(first, changed)
        self.assertFalse(result["identical"])
        self.assertEqual(result["differing"], ["model.safetensors"])
        self.assertFalse(m0.compare_fetch_manifests(first, dict(first, commit_sha="2" * 40))["identical"])
        self.assertFalse(m0.compare_fetch_manifests(first, dict(first, files=first["files"][:1]))["identical"])


# --------------------------------------------- CLI: manifest -> finalize (no model)
def write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)


def make_published_repo(root: Path) -> tuple[Path, Path]:
    """Two tiny snapshot directories shaped like the publisher's (benchmark data only, no weights)."""
    base, target = root / "derisked", root / "zero_cool_mini"
    for directory in (base, target):
        directory.mkdir(parents=True)
        (directory / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
        (directory / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}), encoding="utf-8")
    bench = target / m0.DEFAULT_BENCHMARK_SUBDIR
    packs = target / m0.DEFAULT_PROMPT_PACK_SUBDIR
    write_jsonl_gz(packs / "gsm8k_1319.jsonl.gz",
                   [{"id": f"gsm8k-{i:04d}", "question": f"{i}+1?", "gold": str(i + 1)} for i in range(40)])
    write_jsonl_gz(packs / "mmlu_pro_500.jsonl.gz",
                   [{"question_id": 1000 + i, "question": "Q", "options": ["x", "y"], "answer": "A",
                     "category": ("law", "math")[i % 2]} for i in range(40)])
    (packs / "tool_use_smoke_8.jsonl").write_text("".join(json.dumps(
        {"id": f"tool-{i}", "messages": [{"role": "user", "content": "go"}], "tools": [],
         "expect_tool": "lookup"}) + "\n" for i in range(8)), encoding="utf-8")
    for results, flip in ((m0.DEFAULT_BASE_RESULTS, 4), (m0.DEFAULT_TARGET_RESULTS, 7)):
        directory = bench / results
        gsm = [{"id": f"gsm8k-{i:04d}", "gold": str(i + 1), "correct": i % flip != 0} for i in range(40)]
        mmlu = [{"slice_index": i, "question_id": 1000 + i, "category": ("law", "math")[i % 2],
                 "correct": i % flip != 1} for i in range(40)]
        tool = [{"id": f"tool-{i}", "ok": i != 0} for i in range(8)]
        human = [{"task_id": f"HumanEval/{i}", "passed": True} for i in range(5)]
        write_jsonl_gz(directory / "gsm8k_1319.jsonl.gz", gsm)
        write_jsonl_gz(directory / "mmlu_pro_500_4096.jsonl.gz", mmlu)
        write_jsonl_gz(directory / "tool_use_smoke_8.jsonl.gz", tool)
        write_jsonl_gz(directory / "humaneval_plus_164.jsonl.gz", human)
        (directory / "summary.json").write_text(json.dumps({"suites": {
            "gsm8k_1319": {"metric_key": "correct", "n": 40, "accuracy_pct": 100 * sum(r["correct"] for r in gsm) / 40},
            "mmlu_pro_500_4096": {"metric_key": "correct", "n": 40, "passed": sum(r["correct"] for r in mmlu)},
            "tool_use_smoke_8": {"metric_key": "ok", "n": 8, "passed": 7},
            "humaneval_plus_164": {"metric_key": "passed", "n": 5, "passed": 5}}}), encoding="utf-8")
    return base, target


def synthetic_replay(manifest: dict, bench: Path, role: str, *, flips: int = 0, cache_exact: int = 5) -> dict:
    published = m0._published_lookup(manifest, bench, role)
    items = []
    for entry in manifest["suites"]:
        for item_id in entry["item_ids"]:
            grade = bool(published[entry["suite"]][item_id])
            if flips and entry["suite"] == "gsm8k_1319" and len([i for i in items if i["ours"] != i["published"]]) < flips:
                items.append({"suite": entry["suite"], "item_id": item_id, "ours": not grade, "published": grade})
            else:
                items.append({"suite": entry["suite"], "item_id": item_id, "ours": grade, "published": grade})
    memory = {"base_gib": 5.1, "expert_gib": 45.5, "embed_gib": 0.86, "unembed_gib": 0.86, "visual_gib": 0.59,
              "vram_total_gib": 79.6, "vram_free_gib": 26.0, "gpu_name": "NVIDIA H100 80GB HBM3"}
    return {"kind": "m0_parity_replay", "role": role, "manifest_sha256": manifest["manifest_sha256"],
            "transformers_version": "5.26.0", "native_class": "Inkling2LoopForConditionalGeneration", "load_notes": [],
            "preflight_native": {"memory": memory, "mtp": {"mtp_gib": 0.59}, "mem_available_gib": 100.0,
                                 "throughput": {"prefill_tok_s": 2500.0, "decode_tok_s": 21.5},
                                 "path": "native_transformers_bf16_dequantized_experts"},
            "use_cache_check": {"n_items": 5, "n_exact_match": cache_exact},
            "ref_dequant_check": {"n_items": 12, "agreement": 0.75, "max_new_tokens": 64, "n_exact_items": 6},
            "parity": {"n_items": len(items), "n_expected": len(items), "complete": True, "items": items}}


class CliTests(unittest.TestCase):
    def run_cli(self, *argv: str) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(m0.main(list(argv)), 0)
        return buffer.getvalue()

    def test_manifest_and_finalize_write_the_m0_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, target = make_published_repo(root)
            out = root / "out"
            fetch = root / "fetch_base.json"
            fetch.write_text(json.dumps({"repo_id": "org/base", "commit_sha": "1" * 40, "commit_verified": True}))
            log = self.run_cli("manifest", "--base", str(base), "--target", str(target), "--out", str(out),
                               "--base-fetch-manifest", str(fetch))
            self.assertIn("publisher granularity: per_item", log)
            manifest = json.loads((out / "parity_manifest.json").read_text())
            self.assertTrue(m0.verify_manifest_hash(manifest))
            self.assertEqual(manifest["publisher_granularity"], "per_item")
            self.assertEqual(manifest["checkpoints"]["base"]["commit_sha"], "1" * 40)
            template_sha = hashlib.sha256(b"{{ messages }}").hexdigest()
            self.assertEqual(manifest["chat_template"]["sha256"], {"base": template_sha, "target": template_sha})
            suites = {entry["suite"]: entry for entry in manifest["suites"]}
            self.assertEqual({name: (e["replay"], e["n_pinned"]) for name, e in suites.items()},
                             {"gsm8k_1319": ("supported", 26), "mmlu_pro_500_4096": ("supported", 26),
                              "tool_use_smoke_8": ("supported", 8), "humaneval_plus_164": ("skipped_unavailable", 0)})
            self.assertIn("sandbox", suites["humaneval_plus_164"]["replay_reason"])
            self.assertEqual(manifest["decoding"]["max_new_tokens"],
                             {"gsm8k_1319": 8192, "mmlu_pro_500_4096": 4096, "tool_use_smoke_8": 2048})
            self.assertAlmostEqual(suites["gsm8k_1319"]["published_aggregate"]["base"], 0.75)
            self.assertEqual(suites["mmlu_pro_500_4096"]["files"]["base"]["metric_key"], "correct")
            self.assertTrue(all(item["suite"] != "tool_use_smoke_8" for item in manifest["use_cache_check"]["items"]))
            first_bytes = (out / "parity_manifest.json").read_bytes()
            self.run_cli("manifest", "--base", str(base), "--target", str(target), "--out", str(out),
                         "--base-fetch-manifest", str(fetch))
            self.assertEqual((out / "parity_manifest.json").read_bytes(), first_bytes)  # byte-reproducible

            bench = target / m0.DEFAULT_BENCHMARK_SUBDIR
            for role in m0.ROLES:
                m0.write_json(out / f"replay_{role}.json", synthetic_replay(manifest, bench, role))
            m0.write_json(out / "m1_static_summary.json", {"sparse_delta_gib": 1.2656, "tensors_modified": 312,
                                                           "tensors_total": 1244, "stacked_experts": {}})
            (out / "run_notes.md").write_text("- replayed on one H100\n", encoding="utf-8")
            log = self.run_cli("finalize", "--out", str(out))
            self.assertIn(m0.PARITY_VERIFIED_PER_ITEM, log)
            preflight = json.loads((out / "m0_preflight.json").read_text())
            for key in ("base_weights_gib", "unembed_gib", "mtp_gib", "sparse_delta_gib", "kv_headroom_gib",
                        "prefill_tok_s", "decode_tok_s", "parity_verdict"):
                self.assertIn(key, preflight)
                self.assertIsNotNone(preflight[key], key)
            self.assertEqual(preflight["parity_verdict"], m0.PARITY_VERIFIED_PER_ITEM)
            self.assertEqual(preflight["hardware"], "h100")
            self.assertAlmostEqual(preflight["base_weights_gib"], 5.1 + 45.5 + 0.86 + 0.59)
            self.assertAlmostEqual(preflight["kv_headroom_gib"], 26.0 - 1.2656)
            self.assertEqual(preflight["manifest_sha256"], manifest["manifest_sha256"])
            self.assertFalse(preflight["native_path_fits_rtx5090"])
            self.assertEqual(preflight["verdict"]["informational_checks"][0]["gating"], False)
            report = (out / "m0_parity_report.md").read_text()
            self.assertIn(f"**Verdict: `{m0.PARITY_VERIFIED_PER_ITEM}`**", report)
            self.assertIn(manifest["manifest_sha256"], report)
            self.assertIn("humaneval_plus_164", report)
            self.assertIn("## Run notes\n\n- replayed on one H100\n", report)
            self.assertTrue(report.rstrip().endswith(m0.UNTRUSTED_DATA_NOTICE))

            # an honest failure: four verdict disagreements on the base and a diverged use_cache item
            m0.write_json(out / "replay_base.json", synthetic_replay(manifest, bench, "base", flips=4, cache_exact=4))
            log = self.run_cli("finalize", "--out", str(out))
            self.assertIn(m0.PARITY_FAILED, log)
            preflight = json.loads((out / "m0_preflight.json").read_text())
            self.assertEqual(preflight["parity_verdict"], m0.PARITY_FAILED)
            reasons = " | ".join(preflight["blocking_reasons"])
            self.assertIn("per_item_agreement[base]", reasons)
            self.assertIn("use_cache_consistency", reasons)
            self.assertIn("blocks M2", (out / "m0_parity_report.md").read_text())

            # an incomplete replay can never verify
            partial = synthetic_replay(manifest, bench, "base")
            partial["parity"]["complete"] = False
            m0.write_json(out / "replay_base.json", partial)
            self.run_cli("finalize", "--out", str(out))
            preflight = json.loads((out / "m0_preflight.json").read_text())
            self.assertEqual(preflight["parity_verdict"], m0.PARITY_FAILED)
            self.assertIn("incomplete", preflight["blocking_reasons"][-1])

            # replays made with another manifest, or an edited manifest, are refused
            m0.write_json(out / "replay_base.json", dict(synthetic_replay(manifest, bench, "base"),
                                                         manifest_sha256=SHA_A))
            with self.assertRaises(SystemExit):
                m0.main(["finalize", "--out", str(out)])
            manifest["n_parity"] = 61
            m0.write_json(out / "parity_manifest.json", manifest)
            with self.assertRaises(SystemExit):
                m0.main(["finalize", "--out", str(out)])

    def test_finalize_records_the_runtime_and_refuses_protocol_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, target = make_published_repo(root)
            out = root / "out"
            self.run_cli("manifest", "--base", str(base), "--target", str(target), "--out", str(out))
            manifest = json.loads((out / "parity_manifest.json").read_text())
            self.assertEqual((manifest["decoding"]["expert_weights"], manifest["decoding"]["compute_dtype"]),
                             ("exact_fp32_amax", "fp32"))
            bench = target / m0.DEFAULT_BENCHMARK_SUBDIR

            def replay(role, **extra):
                data = synthetic_replay(manifest, bench, role)
                data.update({
                    "trust_remote_code": False, "torch_version": "2.14.1+cu130", "experts_implementation": "eager",
                    "runtime_path": m0.runtime_path("exact_fp32_amax", "fp32"), "expert_weights": "exact_fp32_amax",
                    "compute_dtype": "fp32", "attention_implementation": "eager",
                    "compute": {"compute_dtype": "float32", "expert_banks_patched": 24},
                    "numerics": {"after": {"cuda.matmul.allow_tf32": False, "cudnn.allow_tf32": False}},
                    "expert_weight_repair": {
                        "expert_slices": 3072,
                        "loader": {"w13_bit_equal_before": 926, "w2_bit_equal_before": 932,
                                   "w13_max_abs_error_over_expert_max_before": 0.00594,
                                   "w2_max_abs_error_over_expert_max_before": 0.00605},
                        "verified_reread": {"w13_bit_equal": 3072, "w2_bit_equal": 3072, "all_bit_equal": True}},
                    "use_cache_check": {"n_items": 5, "n_exact_match": 5,
                                        "teacher_forced_max_abs_logit_diff_top_k": 3.8e-05,
                                        "teacher_forced_argmax_mismatches": 0}})
                data["preflight_native"]["path"] = data["runtime_path"]
                data.update(extra)
                return data

            for role in m0.ROLES:
                m0.write_json(out / f"replay_{role}.json", replay(role))
            log = self.run_cli("finalize", "--out", str(out))
            self.assertIn(m0.PARITY_VERIFIED_PER_ITEM, log)
            preflight = json.loads((out / "m0_preflight.json").read_text())
            runtime = preflight["runtime"]
            self.assertEqual(preflight["runtime_path"], "native_transformers_bf16_exact_fp32_amax_experts_fp32_compute")
            self.assertIs(runtime["trust_remote_code"], False)
            self.assertEqual((runtime["native_class"], runtime["transformers_version"]),
                             ("Inkling2LoopForConditionalGeneration", "5.26.0"))
            self.assertIn("no remote code", runtime["framework"])
            self.assertEqual(runtime["pinned"], {"experts_implementation": "eager", "use_hub_kernels": False,
                                                 "expert_weights": "exact_fp32_amax", "compute_dtype": "fp32",
                                                 "tf32": False, "cudnn_deterministic": True})
            self.assertEqual(runtime["expert_weight_repair"]["verified_reread"],
                             {"w13_bit_equal": 3072, "w2_bit_equal": 3072, "all_bit_equal": True})
            self.assertEqual(runtime["use_cache"]["n_exact_match"], 5)
            self.assertEqual(preflight["per_checkpoint"]["target"]["runtime"]["compute_dtype"], "fp32")
            report = (out / "m0_parity_report.md").read_text()
            self.assertIn("Expert weights: `exact_fp32_amax`; arithmetic: `compute_dtype=fp32`, TF32 off", report)
            self.assertIn("w13 926 / 3072 and w2 932 / 3072 expert slices were bit-equal", report)
            self.assertIn("re-read from the checkpoint: w13 3072 / 3072, w2 3072 / 3072", report)
            self.assertIn("max |diff| over the top-20 tokens 3.8e-05, arg-max mismatches 0", report)
            self.assertIn("`trust_remote_code=False`", report)
            self.assertNotIn("PROTOCOL OVERRIDE", report)

            # a diagnostic ablation that left the pinned runtime can never verify, whatever it measured
            m0.write_json(out / "replay_target.json", replay("target", protocol_override={
                "pinned": {"expert_weights": "exact_fp32_amax", "compute_dtype": "fp32"},
                "used": {"expert_weights": "exact_fp32_amax", "compute_dtype": "native"}}))
            log = self.run_cli("finalize", "--out", str(out))
            self.assertIn(m0.PARITY_FAILED, log)
            preflight = json.loads((out / "m0_preflight.json").read_text())
            self.assertEqual(preflight["parity_verdict"], m0.PARITY_FAILED)
            self.assertIn("protocol override", preflight["blocking_reasons"][-1])
            self.assertIn("**PROTOCOL OVERRIDE**", (out / "m0_parity_report.md").read_text())

    def test_sharded_parity_items_merge_into_one_replay(self):
        self.assertEqual(m0._parse_items(None), set())
        self.assertEqual(m0._parse_items("gsm8k_1319/gsm8k-0001, mmlu_pro_500_4096/5861"),
                         {("gsm8k_1319", "gsm8k-0001"), ("mmlu_pro_500_4096", "5861")})
        with self.assertRaises(ValueError):
            m0._parse_items("gsm8k-0001")
        self.assertEqual(m0._parse_shard("1/2"), (1, 2))
        self.assertIsNone(m0._parse_shard(None))
        with self.assertRaises(ValueError):
            m0._parse_shard("2/2")
        self.assertEqual(m0._items_file_name("base"), "replay_base_items.jsonl")
        self.assertEqual(m0._items_file_name("base", (1, 2)), "replay_base_items.shard1of2.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, target = make_published_repo(root)
            out = root / "out"
            self.run_cli("manifest", "--base", str(base), "--target", str(target), "--out", str(out))
            manifest = json.loads((out / "parity_manifest.json").read_text())
            todo = m0._parity_todo(manifest)
            self.assertEqual(len(todo), 60)
            self.assertEqual(sorted(todo[0::2] + todo[1::2]), sorted(todo))  # shards partition the pinned items
            sha = manifest["manifest_sha256"]

            def record(key, role="base", manifest_sha256=sha):
                return {"suite": key[0], "item_id": key[1], "ours": True, "published": True, "pred": "1",
                        "gold": "1", "finish_reason": "stop", "completion_tokens": 10, "seconds": 2.5,
                        "role": role, "manifest_sha256": manifest_sha256}

            def write(name, keys, **kwargs):
                (out / name).write_text("".join(json.dumps(record(key, **kwargs)) + "\n" for key in keys))

            write(m0._items_file_name("base", (0, 2)), todo[0::2])
            m0.write_json(out / "replay_base.json", {"role": "base", "manifest_sha256": sha,
                                                     "use_cache_check": GOOD_CACHE})
            self.run_cli("merge-parity", "--out", str(out), "--role", "base")
            half = json.loads((out / "replay_base.json").read_text())
            self.assertEqual((half["parity"]["n_items"], half["parity"]["complete"]), (30, False))
            self.assertEqual(half["use_cache_check"], GOOD_CACHE)  # the other phases are left alone
            write(m0._items_file_name("base", (1, 2)), todo[1::2])
            log = self.run_cli("merge-parity", "--out", str(out), "--role", "base")
            self.assertIn("60/60", log)
            merged = json.loads((out / "replay_base.json").read_text())["parity"]
            self.assertTrue(merged["complete"])
            self.assertEqual([(i["suite"], i["item_id"]) for i in merged["items"]], todo)  # manifest order
            self.assertEqual(merged["items_files"], ["replay_base_items.shard0of2.jsonl",
                                                     "replay_base_items.shard1of2.jsonl"])
            self.assertEqual((merged["completion_tokens"], merged["wall_seconds"]), (600, 150.0))
            # another job's shard, mounted elsewhere, counts as already replayed
            other = root / "other_volume"
            other.mkdir()
            (out / m0._items_file_name("base", (1, 2))).rename(other / m0._items_file_name("base", (1, 2)))
            self.assertEqual(len(m0._load_parity_records(out, "base", sha)), 30)
            both = m0._load_parity_records(out, "base", sha, [other])
            self.assertEqual(len(both), 60)
            block = m0._parity_block(todo, both, out, "base", None, [other])
            self.assertTrue(block["complete"])
            self.assertEqual(len(block["items_files"]), 2)
            (other / m0._items_file_name("base", (1, 2))).rename(out / m0._items_file_name("base", (1, 2)))
            # items replayed for another manifest or another checkpoint are refused
            write("replay_base_items.shard9of9.jsonl", todo[:1], manifest_sha256=SHA_A)
            with self.assertRaises(SystemExit):
                m0.main(["merge-parity", "--out", str(out), "--role", "base"])
            write("replay_base_items.shard9of9.jsonl", todo[:1], role="target")
            with self.assertRaises(SystemExit):
                m0.main(["merge-parity", "--out", str(out), "--role", "base"])
            with self.assertRaises(SystemExit):
                m0.main(["merge-parity", "--out", str(out), "--role", "target"])  # no main replay yet

    def test_measurements_for_aggregate_only_publishers(self):
        suites = [synthetic_suite("gsm", 300, graded=False), synthetic_suite("mmlu", 120, graded=False)]
        manifest = build(suites, n_parity=120, max_new_tokens=64)
        self.assertEqual(manifest["publisher_granularity"], "aggregate_only")
        replays = {}
        for role, rate in (("base", 0.65), ("target", 0.80)):
            items = []
            for entry in manifest["suites"]:
                cut = round(rate * len(entry["item_ids"]))
                items += [{"suite": entry["suite"], "item_id": item_id, "ours": index < cut, "published": None}
                          for index, item_id in enumerate(entry["item_ids"])]
            replays[role] = {"parity": {"items": items}, "use_cache_check": GOOD_CACHE,
                             "ref_dequant_check": GOOD_REF}
        measurements = m0.measurements_from_replays(manifest, replays)
        self.assertEqual(measurements["publisher_granularity"], "aggregate_only")
        self.assertEqual(measurements["base"]["suites"][0], {"suite": "gsm", "metric": "binary", "p_pub": 0.66,
                                                             "suite_size": 300, "n": 60, "k": 39})
        verdict = m0.evaluate_m0_parity_verdict(**measurements)
        self.assertEqual(verdict["parity_verdict"], m0.PARITY_VERIFIED_AGGREGATE_PLUS_REF_DEQUANT)
        replays["target"]["ref_dequant_check"] = dict(GOOD_REF, agreement=0.97)
        verdict = m0.evaluate_m0_parity_verdict(**m0.measurements_from_replays(manifest, replays))
        self.assertEqual(verdict["parity_verdict"], m0.PARITY_FAILED)
        self.assertEqual(failed_checks(verdict), ["fp32_active_expert_reference_dequant"])


# ----------------------------- real-layout packed shards: inspection + FP32 reference
def make_packed_checkpoint(directory: Path, *, experts: int = 4, hidden: int = 32, inner: int = 32,
                           seed: int = 0, router_shift: float = 0.0) -> Path:
    """Tiny checkpoint in the real Inkling2 key layout: layer 0 NVFP4, layer 1 MXFP8, interleaved w13."""
    generator = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for layer, encode in ((0, ql.quantize_nvfp4), (1, ql.quantize_mxfp8)):
        prefix = f"model.llm.layers.{layer}.mlp."
        for name, shape in (("w13_weight", (experts, 2 * inner, hidden)), ("w2_weight", (experts, hidden, inner))):
            packed = encode(torch.randn(shape, generator=generator) * 0.05)
            tensors[f"{prefix}experts.{name}"] = packed["weight"]
            tensors[f"{prefix}experts.{name}_scale"] = packed["scale"]
            if "amax" in packed:
                tensors[f"{prefix}experts.{name}_amax"] = packed["amax"]
                tensors[f"{prefix}experts.{name}_outer_scale_denominator"] = packed["outer_scale_denominator"].reshape(1)
        gate = torch.randn((experts, hidden), generator=torch.Generator().manual_seed(100 + layer)) * 0.05
        tensors[f"{prefix}gate.weight"] = (gate + router_shift).to(torch.bfloat16)
    tensors["model.llm.embed.weight"] = torch.randn((16, hidden), generator=generator).to(torch.bfloat16)
    tensors["model.llm.unembed.weight"] = torch.randn((16, hidden), generator=generator).to(torch.bfloat16)
    directory.mkdir(parents=True, exist_ok=True)
    save_file(tensors, directory / "model-00001-of-00001.safetensors")
    (directory / "config.json").write_text(json.dumps(
        {"model_type": "inkling2_loop", "text_config": {"mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0}}))
    (directory / "hf_quant_config.json").write_text(json.dumps({"quant_method": "modelopt", "model": {
        "parameter_groups": [
            {"compute_dtype": "nvfp4", "weight_block_shape": [1, 16],
             "required_activation_quantization": {"scale_selection_rule": "fouroversix_mae"},
             "tensors": ["model.llm.layers.0.mlp.experts.w13_weight", "model.llm.layers.0.mlp.experts.w2_weight"]},
            {"compute_dtype": "mxfp8", "weight_block_shape": [1, 32],
             "tensors": ["model.llm.layers.1.mlp.experts.w13_weight", "model.llm.layers.1.mlp.experts.w2_weight"]},
        ]}}))
    return directory


class UpstreamStyleExperts(torch.nn.Module):
    """The eager expert loop of ``transformers`` 5.26 ``Inkling2LoopExperts`` (BF16 weights, FP32 gate)."""

    def __init__(self, packed: ql.PackedExperts):
        super().__init__()
        self.num_experts = packed.num_experts
        self.gate_up_proj = torch.nn.Parameter(packed.gate_up_proj().to(torch.bfloat16), requires_grad=False)
        self.down_proj = torch.nn.Parameter(packed.dequantize("w2_weight").to(torch.bfloat16), requires_grad=False)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        for expert in range(self.num_experts):
            token_idx, top_k_pos = torch.where(top_k_index == expert)
            if not len(token_idx):
                continue
            gate, up = F.linear(hidden_states[token_idx], self.gate_up_proj[expert]).float().chunk(2, dim=-1)
            mixed = (torch.tanh(gate / 4.0) * 4.0 * torch.sigmoid(gate) * torch.tanh(up / 25.0) * 25.0)
            current = F.linear(mixed.to(hidden_states.dtype), self.down_proj[expert])
            out.index_add_(0, token_idx, (current * top_k_weights[token_idx, top_k_pos, None]).float())
        return out.to(hidden_states.dtype)


class PackedShardTests(unittest.TestCase):
    def make_replayer(self, root: Path):
        """A :class:`Replayer` around a fake native model (no transformers load)."""
        checkpoint = make_packed_checkpoint(root / "ckpt")
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList()
        for layer in range(2):
            block = torch.nn.Module()
            block.mlp = torch.nn.Module()
            block.mlp.experts = UpstreamStyleExperts(ql.load_inkling2_experts(checkpoint, layer))
            model.layers.append(block)
        replayer = m0.Replayer.__new__(m0.Replayer)
        replayer.torch, replayer.ql, replayer.log = torch, ql, print
        replayer.checkpoint_dir, replayer.device, replayer.model = checkpoint, "cpu", model
        replayer.config_json = json.loads((checkpoint / "config.json").read_text())
        replayer.quant_config = json.loads((checkpoint / "hf_quant_config.json").read_text())
        replayer.reference_layers, replayer.path = [], "native_transformers_bf16_dequantized_experts"
        return replayer

    def test_inspect_real_layout_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = make_packed_checkpoint(Path(tmp) / "ckpt")
            report = m0.inspect_checkpoint(checkpoint, sample_experts=2, upstream=False, log=lambda _: None)
            self.assertEqual((report["nvfp4_layers"], report["mxfp8_layers"]), ([0], [1]))
            summary = report["summary"]
            self.assertTrue(summary["all_schemes_match_hf_quant_config"] and summary["all_finite"])
            self.assertTrue(summary["all_nvfp4_denominators_6x448"])
            # NVFP4 re-encodes byte-for-byte; a random MXFP8 block whose maximum rounds down to exactly
            # 224 steps re-encodes one exponent lower, so the synthetic MXFP8 layer is only near-identical
            for name in ("w13_weight", "w2_weight"):
                self.assertEqual(report["layers"][0]["tensors"][name]["reencode_code_byte_match"], 1.0)
                self.assertEqual(report["layers"][0]["tensors"][name]["reencode_scale_match"], 1.0)
                self.assertGreater(report["layers"][1]["tensors"][name]["reencode_code_byte_match"], 0.85)
            self.assertIsNone(summary["all_bf16_equal_upstream_dequantize_op"])  # upstream op not requested
            nvfp4 = report["layers"][0]["tensors"]["w13_weight"]
            self.assertEqual((nvfp4["scheme"], nvfp4["block"], nvfp4["weight_dtype"]), ("nvfp4", 16, "uint8"))
            self.assertEqual(nvfp4["weight_shape"], [4, 64, 16])  # two E2M1 codes per byte
            self.assertEqual(nvfp4["scale_shape"], [4, 64, 2])
            self.assertEqual(nvfp4["outer_scale_denominator"], [2688.0])
            self.assertEqual(nvfp4["weight_scale_rule"], "static_6")
            mxfp8 = report["layers"][1]["tensors"]["w2_weight"]
            self.assertEqual((mxfp8["scheme"], mxfp8["block"], mxfp8["scale_dtype"]), ("mxfp8", 32, "uint8"))
            self.assertTrue(mxfp8["exactly_bf16_representable"])  # E4M3 x 2^e always fits BF16
            self.assertEqual(report["hf_quant_config"]["expert_layers"][0]["scheme"], "nvfp4")
            self.assertGreater(report["footprint_gib"]["unembed_gib"], 0)

    def test_packed_tensors_are_copied_out_of_the_shard_mapping(self):
        """Regression (real 19.5 GB shard): loaded expert tensors must not pin a whole-file mmap each."""
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = make_packed_checkpoint(Path(tmp) / "ckpt")
            keys = [f"model.llm.layers.{layer}.mlp.experts.{name}" for layer in range(2)
                    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")]
            tensors = ql.read_tensors(checkpoint, keys)
            self.assertEqual(list(tensors), keys)
            layers = [ql.load_inkling2_experts(checkpoint, layer) for layer in range(2)]
            maps = Path("/proc/self/maps")
            if maps.exists():
                self.assertNotIn(str(checkpoint), maps.read_text())  # nothing still maps the shard
            from safetensors.torch import load_file

            reference = load_file(checkpoint / "model-00001-of-00001.safetensors")
            for key in keys:
                self.assertEqual(tensors[key].dtype, reference[key].dtype)
                self.assertTrue(torch.equal(tensors[key].view(torch.uint8), reference[key].view(torch.uint8)))
            self.assertEqual(layers[0].tensors["w13_weight"].dtype, torch.uint8)  # still packed
            self.assertEqual(layers[1].tensors["w13_weight"].dtype, torch.float8_e4m3fn)
            with self.assertRaises(KeyError):
                ql.read_tensors(checkpoint, ["missing.key"])

    def test_static_summary_separates_routers_from_experts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = make_packed_checkpoint(Path(tmp) / "base")
            target = make_packed_checkpoint(Path(tmp) / "target", router_shift=0.01)
            summary = m0.diff_checkpoints(base, target, log=lambda _: None)
            self.assertEqual(summary["kind"], "m1_static_summary")
            self.assertEqual((summary["tensors_total"], summary["tensors_modified"]), (16, 2))
            self.assertEqual(summary["router_weights_modified"], 2)
            self.assertEqual(list(summary["modified_by_family"]), ["model.llm.layers.N.mlp.gate.weight"])
            self.assertTrue(summary["stacked_experts"]["all_expert_tensors_byte_identical"])
            self.assertEqual(summary["stacked_experts"]["slices_modified"], 0)
            self.assertFalse(summary["embed_modified"] or summary["unembed_modified"])
            self.assertAlmostEqual(summary["sparse_delta_gib"], 2 * 4 * 32 * 2 / 2 ** 30)
            self.assertAlmostEqual(summary["delta_abs_max_overall"], 0.01, delta=2e-3)
            same = m0.diff_checkpoints(base, base, log=lambda _: None)
            self.assertEqual((same["tensors_modified"], same["sparse_delta_gib"]), (0, 0.0))

    def test_fp32_active_expert_reference_swap(self):
        with tempfile.TemporaryDirectory() as tmp:
            replayer = self.make_replayer(Path(tmp))
            modules = replayer.expert_modules()
            self.assertEqual([(layer, name) for layer, name, _ in modules],
                             [(0, "layers.0.mlp.experts"), (1, "layers.1.mlp.experts")])
            generator = torch.Generator().manual_seed(3)
            hidden = torch.randn((6, 32), generator=generator).to(torch.bfloat16)
            weights, index = torch.softmax(torch.randn((6, 4), generator=generator), -1).topk(2, dim=-1)
            native = [module(hidden, index, weights) for _, _, module in modules]

            report = replayer.swap_in_reference(verify=True)
            self.assertEqual(replayer.path, "packed_fp32_active_expert_reference")
            self.assertEqual([layer["scheme"] for layer in report["layers"]], ["nvfp4", "mxfp8"])
            self.assertEqual((report["expert_slices"], report["w13_slices_bit_equal_native"],
                              report["w2_slices_bit_equal_native"]), (8, 8, 8))
            self.assertTrue(report["all_bit_equal_native"])
            self.assertEqual(report["by_scheme"]["nvfp4"], {"expert_slices": 4, "w13_bit_equal_native": 4,
                                                            "w2_bit_equal_native": 4})
            self.assertEqual(report["w13_max_abs_error_over_expert_max"] > 0, True)  # BF16 rounding only
            self.assertLess(report["w13_max_abs_error_over_expert_max"], 2 ** -8)
            for (_, _, module), want in zip(modules, native):
                self.assertFalse(hasattr(module, "gate_up_proj") or hasattr(module, "down_proj"))  # BF16 copy freed
                got = module(hidden, index, weights)
                self.assertEqual(got.dtype, hidden.dtype)
                # same function up to BF16 rounding of the weights and of the matmuls
                torch.testing.assert_close(got.float(), want.float(), rtol=0.05, atol=0.02)
                # a routing sentinel (index == num_experts) contributes nothing
                padded = torch.cat((index, torch.full((6, 1), 4)), dim=1)
                padded_weights = torch.cat((weights, torch.ones(6, 1)), dim=1)
                torch.testing.assert_close(module(hidden, padded, padded_weights).float(), got.float())
            plain = [module(hidden, index, weights) for _, _, module in modules]
            replayer.set_reference_activation_quant(True)
            quantized = [module(hidden, index, weights) for _, _, module in modules]
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(plain, quantized)))
            replayer.set_reference_activation_quant(False)
            for a, b in zip(plain, [module(hidden, index, weights) for _, _, module in modules]):
                self.assertTrue(torch.equal(a, b))

    def test_reference_swap_reports_weights_that_differ_from_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            replayer = self.make_replayer(Path(tmp))
            experts = replayer.model.layers[1].mlp.experts
            with torch.no_grad():
                experts.down_proj[2, 0, 0] += 0.5
            report = replayer.swap_in_reference(verify=True)
            self.assertFalse(report["all_bit_equal_native"])
            self.assertEqual(report["w13_slices_bit_equal_native"], 8)
            self.assertEqual(report["w2_slices_bit_equal_native"], 7)
            self.assertEqual(report["layers"][1]["w2_experts_bit_equal_native"], 3)

    def test_reference_swap_explains_a_loader_that_rounds_amax_to_bf16(self):
        """transformers 5.26 casts the FP32 NVFP4 ``amax`` to BF16 before dequantizing: detect and explain it."""
        with tempfile.TemporaryDirectory() as tmp:
            replayer = self.make_replayer(Path(tmp))
            packed = ql.load_inkling2_experts(replayer.checkpoint_dir, 0)
            self.assertFalse(torch.equal(packed.tensors["w13_weight_amax"],
                                         packed.tensors["w13_weight_amax"].to(torch.bfloat16).float()))
            rounded = ql.PackedExperts(
                {key: value.to(torch.bfloat16).float() if key.endswith("_amax") else value
                 for key, value in packed.tensors.items()}, w13_layout="interleaved")
            experts = replayer.model.layers[0].mlp.experts
            with torch.no_grad():
                experts.gate_up_proj.copy_(rounded.gate_up_proj().to(torch.bfloat16))
                experts.down_proj.copy_(rounded.dequantize("w2_weight").to(torch.bfloat16))
            report = replayer.swap_in_reference(verify=True)
            self.assertFalse(report["all_bit_equal_native"])
            self.assertLess(report["by_scheme"]["nvfp4"]["w13_bit_equal_native"], 4)
            self.assertEqual(report["by_scheme"]["mxfp8"], {"expert_slices": 4, "w13_bit_equal_native": 4,
                                                            "w2_bit_equal_native": 4})
            self.assertTrue(report["all_bit_equal_native_with_amax_cast"])  # fully explained by the cast
            self.assertEqual((report["w13_slices_bit_equal_native_with_amax_cast"],
                              report["w2_slices_bit_equal_native_with_amax_cast"]), (8, 8))
            self.assertLess(report["w13_max_abs_error_over_expert_max"], 2 ** -7)

    def test_mode_a_recipe_check_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = make_packed_checkpoint(root / "base")
            target = root / "target"
            target.mkdir()
            generator = torch.Generator().manual_seed(9)
            from safetensors.torch import load_file

            tensors = load_file(base / "model-00001-of-00001.safetensors")
            keys = [f"model.llm.layers.{layer}.mlp.gate.weight" for layer in range(2)]
            deltas = {key: torch.randn(tensors[key].shape, generator=generator) * 1e-3 for key in keys}
            for key in keys:  # fp32 scale, fp32 accumulate, round to nearest even
                tensors[key] = (tensors[key].float() + 1.35 * deltas[key]).to(torch.bfloat16)
            save_file(tensors, target / "model-00001-of-00001.safetensors")
            (target / "RECIPE" / "deltas").mkdir(parents=True)
            deltas_path = target / m0.DEFAULT_DELTAS
            save_file(deltas, deltas_path)
            peak = max(float(delta.abs().max()) for delta in deltas.values())
            receipt = {"status": "REBUILD_PASS", "scale": 1.35, "total_tensors": 16, "modified_tensors": 2,
                       "untouched_byte_exact": 14, "delta_abs_max_overall": round(1.35 * peak, 6),
                       "base_shard_sha256": m0.sha256_file(base / "model-00001-of-00001.safetensors"),
                       "out_shard_sha256": m0.sha256_file(target / "model-00001-of-00001.safetensors"),
                       "deltas_sha256": m0.sha256_file(deltas_path), "fold_stats": [{"key": key} for key in keys]}
            (target / "fold_receipt.json").write_text(json.dumps(receipt))
            out = root / "out"
            m0.write_json(out / "m1_static_summary.json", m0.diff_checkpoints(base, target, log=lambda _: None))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(m0.main(["recipe-check", "--base", str(base), "--target", str(target),
                                          "--out", str(out), "--skip-rounding-loss"]), 0)
            report = json.loads((out / "recipe_mode_a.json").read_text())
            self.assertEqual((report["status"], report["mode"], report["scale"]), ("EXACT_BIT_MATCH", "mode_a", 1.35))
            self.assertEqual(report["scale_source"], "publisher fold_receipt.json")
            self.assertIn("fp32_scale_fp32_accum_rtne", report["matching_recipes"])
            self.assertEqual(report["delta_tensors"], {"count": 2, "dtypes": ["F32"],
                                                       "families": ["model.llm.layers.N.mlp.gate.weight"]})
            self.assertTrue(report["publisher_receipt"]["verified"])
            self.assertEqual(report["publisher_receipt"]["unverified"], [])
            self.assertTrue(report["adapter_receipt_schema"]["adapter_would_fail_closed"])
            # the wrong scale does not reproduce the target
            with redirect_stdout(io.StringIO()):
                m0.main(["recipe-check", "--base", str(base), "--target", str(target), "--out", str(out),
                         "--scale", "1.0", "--skip-rounding-loss"])
            wrong = json.loads((out / "recipe_mode_a.json").read_text())
            self.assertEqual(wrong["status"], "UNEXPLAINED_RESIDUAL")
            self.assertEqual(wrong["publisher_receipt"]["failed"], ["delta_abs_max_overall", "scale"])
            # no deltas shipped: recorded, not an error
            deltas_path.unlink()
            with redirect_stdout(io.StringIO()):
                m0.main(["recipe-check", "--base", str(base), "--target", str(target), "--out", str(out)])
            self.assertEqual(json.loads((out / "recipe_mode_a.json").read_text())["status"], "SKIPPED_NO_DELTAS")

    def test_every_loader_call_pins_trust_remote_code_false(self):
        source = Path(m0.__file__).read_text(encoding="utf-8")
        self.assertNotIn("trust_remote_code=True", source)
        self.assertNotIn("weights_only=False", source)
        self.assertNotIn("allow_pickle=True", source)
        self.assertNotIn("torch.load(", source)
        self.assertNotIn("pickle", source.replace("unpickles", ""))
        for needle in ("AutoTokenizer.from_pretrained", "AutoConfig.from_pretrained"):
            for line in (line for line in source.splitlines() if needle in line):
                self.assertIn("ql.safe_from_pretrained(", line)  # enforces trust_remote_code=False
        self.assertNotIn("AutoModel", source)  # models only load through ql.load_native
        with self.assertRaises(Exception):
            ql.load_native("unused", trust_remote_code=True)


# --------------------------- exact-FP32-amax expert repair (bug #1) and cache parity (bug #2)
class GatedExperts(UpstreamStyleExperts):
    """``UpstreamStyleExperts`` with the upstream ``act_fn`` attribute (softcapped SwiGLU)."""

    def __init__(self, packed: ql.PackedExperts):
        super().__init__(packed)
        self.act_fn = ql.softcapped_swiglu(4.0, 25.0)


def loader_style_model(checkpoint: Path, *, experts_class=UpstreamStyleExperts) -> torch.nn.Module:
    """Fake native model whose NVFP4 banks were dequantized the transformers 5.26 way (``amax`` cast to BF16 first)."""
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for layer in range(2):
        block = torch.nn.Module()
        block.mlp = torch.nn.Module()
        block.mlp.experts = experts_class(ql.with_amax_cast(ql.load_inkling2_experts(checkpoint, layer),
                                                             torch.bfloat16))
        block.mlp.gate = torch.nn.Linear(32, 4, bias=False, dtype=torch.float32)
        block.proj = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        model.layers.append(block)
    model.embed = torch.nn.Embedding(16, 32, dtype=torch.bfloat16)
    return model


class ExpertRepairTests(unittest.TestCase):
    def test_amax_cast_first_differs_from_cast_last(self):
        """The bug: rounding the FP32 ``amax`` to BF16 before the multiply is not the BF16 rounding of the exact decode."""
        with tempfile.TemporaryDirectory() as tmp:
            packed = ql.load_inkling2_experts(make_packed_checkpoint(Path(tmp) / "ckpt"), 0)
            amax = packed.tensors["w13_weight_amax"]
            self.assertEqual(amax.dtype, torch.float32)
            self.assertFalse(torch.equal(amax, amax.to(torch.bfloat16).float()))  # not BF16-representable
            exact13, exact2 = ql.exact_expert_weights(packed, [0, 1, 2, 3], torch.bfloat16)
            self.assertEqual((exact13.dtype, exact2.dtype), (torch.bfloat16, torch.bfloat16))
            self.assertTrue(torch.equal(exact13, packed.gate_up_proj().to(torch.bfloat16)))  # FP32 multiply, then cast
            self.assertTrue(torch.equal(exact2, packed.dequantize("w2_weight").to(torch.bfloat16)))
            cast13, cast2 = ql.exact_expert_weights(ql.with_amax_cast(packed, torch.bfloat16), [0, 1, 2, 3],
                                                    torch.bfloat16)
            self.assertFalse(torch.equal(cast13, exact13))
            self.assertFalse(torch.equal(cast2, exact2))
            # the error is the relative rounding error of amax: below one BF16 ulp of the largest weight
            worst = float(((cast13.float() - packed.gate_up_proj()).abs().flatten(1).amax(1)
                           / packed.gate_up_proj().abs().flatten(1).amax(1)).max())
            self.assertTrue(0 < worst < 2 ** -7)
            # MXFP8 has no amax: the emulation changes nothing
            mx = ql.load_inkling2_experts(Path(tmp) / "ckpt", 1)
            self.assertTrue(torch.equal(ql.with_amax_cast(mx, torch.bfloat16).gate_up_proj(), mx.gate_up_proj()))

    def test_repair_makes_every_slice_bit_equal_and_reread_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = make_packed_checkpoint(Path(tmp) / "ckpt")
            model = loader_style_model(checkpoint)
            self.assertEqual([(layer, name) for layer, name, _ in ql.expert_modules(model)],
                             [(0, "layers.0.mlp.experts"), (1, "layers.1.mlp.experts")])
            before = ql.repair_native_expert_weights(model, checkpoint, apply=False)  # read-only audit
            self.assertFalse(before["applied"] or before["all_bit_equal_before"])
            self.assertEqual(before["expert_slices"], 8)
            self.assertLess(before["by_scheme"]["nvfp4"]["w13_bit_equal_before"], 4)
            self.assertLess(before["by_scheme"]["nvfp4"]["w2_bit_equal_before"], 4)
            self.assertEqual(before["by_scheme"]["mxfp8"]["w13_bit_equal_before"], 4)  # MXFP8 was never affected
            self.assertEqual(before["by_scheme"]["mxfp8"]["w2_bit_equal_before"], 4)
            # every native slice is explained by the loader's amax cast
            self.assertEqual((before["w13_bit_equal_with_amax_cast_before"],
                              before["w2_bit_equal_with_amax_cast_before"]), (8, 8))
            self.assertEqual(before["w13_bit_equal_after"], before["w13_bit_equal_before"])  # nothing written
            snapshot = [m.gate_up_proj.clone() for _, _, m in ql.expert_modules(model)]
            for (_, _, module), kept in zip(ql.expert_modules(model), snapshot):
                self.assertTrue(torch.equal(module.gate_up_proj, kept))

            lines: list[str] = []
            repair = ql.repair_native_expert_weights(model, checkpoint, apply=True, chunk=3, log=lines.append)
            self.assertTrue(repair["applied"] and repair["all_bit_equal_after"])
            self.assertEqual((repair["w13_bit_equal_after"], repair["w2_bit_equal_after"]), (8, 8))
            self.assertGreater(repair["w13_elements_changed"], 0)
            self.assertGreater(repair["w2_elements_changed"], 0)
            self.assertEqual(repair["by_scheme"]["mxfp8"]["w13_elements_changed"], 0)
            self.assertTrue(0 < repair["w13_max_abs_error_over_expert_max_before"] < 2 ** -7)
            self.assertEqual(len(lines), 2)
            self.assertIn("cast to the parameter dtype last", repair["rule"])
            for layer, _, module in ql.expert_modules(model):
                packed = ql.load_inkling2_experts(checkpoint, layer)
                self.assertEqual(module.gate_up_proj.dtype, torch.bfloat16)  # storage dtype kept
                self.assertTrue(torch.equal(module.gate_up_proj, packed.gate_up_proj().to(torch.bfloat16)))
                self.assertTrue(torch.equal(module.down_proj, packed.dequantize("w2_weight").to(torch.bfloat16)))

            verify = ql.repair_native_expert_weights(model, checkpoint, apply=False)  # independent re-read
            self.assertTrue(verify["all_bit_equal_before"])
            self.assertEqual((verify["w13_bit_equal_before"], verify["w2_bit_equal_before"]), (8, 8))
            self.assertEqual((verify["w13_elements_changed"], verify["w2_elements_changed"]), (0, 0))
            again = ql.repair_native_expert_weights(model, checkpoint, apply=True)  # idempotent
            self.assertEqual((again["w13_elements_changed"], again["w2_elements_changed"]), (0, 0))

    def test_repair_compares_bits_and_rejects_a_mismatched_bank(self):
        zero = torch.zeros(2, 3, dtype=torch.bfloat16)
        self.assertEqual(ql._same_bits(zero, -zero).tolist(), [False, False])  # -0.0 is not +0.0
        self.assertEqual(ql._same_bits(zero, zero.clone()).tolist(), [True, True])
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = make_packed_checkpoint(Path(tmp) / "ckpt")
            module = UpstreamStyleExperts(ql.load_inkling2_experts(checkpoint, 0))
            report = ql.repair_expert_module(module, ql.load_inkling2_experts(checkpoint, 0), apply=False)
            self.assertEqual((report["w13_bit_equal_before"], report["w2_bit_equal_before"], report["scheme"]),
                             (4, 4, "nvfp4"))
            with torch.no_grad():
                module.down_proj[1, 0, 0] += 0.5  # one corrupted slice is found and fixed
            report = ql.repair_expert_module(module, ql.load_inkling2_experts(checkpoint, 0))
            self.assertEqual((report["w2_bit_equal_before"], report["w2_bit_equal_after"],
                              report["w2_elements_changed"]), (3, 4, 1))
            other = make_packed_checkpoint(Path(tmp) / "wide", experts=6)
            with self.assertRaises(ValueError):
                ql.repair_expert_module(module, ql.load_inkling2_experts(other, 0))
            self.assertEqual(ql.summarize_expert_repair([])["all_bit_equal_after"], False)  # nothing checked

    def test_replayer_repairs_then_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = make_packed_checkpoint(Path(tmp) / "ckpt")
            replayer = m0.Replayer.__new__(m0.Replayer)
            replayer.torch, replayer.ql, replayer.log = torch, ql, lambda _: None
            replayer.checkpoint_dir, replayer.device, replayer.model = checkpoint, "cpu", loader_style_model(checkpoint)
            replayer.config_json = json.loads((checkpoint / "config.json").read_text())
            replayer.quant_config = json.loads((checkpoint / "hf_quant_config.json").read_text())
            replayer.reference_layers = []
            report = replayer.repair_expert_weights()
            self.assertEqual(report["expert_slices"], 8)
            self.assertLess(report["loader"]["w13_bit_equal_before"], 8)
            self.assertEqual(report["loader"]["w13_bit_equal_with_amax_cast_before"], 8)
            self.assertEqual(report["verified_reread"], {
                "w13_bit_equal": 8, "w2_bit_equal": 8, "all_bit_equal": True,
                "by_scheme": report["verified_reread"]["by_scheme"]})
            self.assertEqual(report["verified_reread"]["by_scheme"]["nvfp4"]["w13_bit_equal_before"], 4)
            # the FP32 reference swap now sees a model that holds the exact dequantization
            swap = replayer.swap_in_reference(verify=True)
            self.assertTrue(swap["all_bit_equal_native"])
            self.assertEqual((swap["w13_slices_bit_equal_native"], swap["w2_slices_bit_equal_native"]), (8, 8))

            # a repair that does not verify must stop the replay
            broken = m0.Replayer.__new__(m0.Replayer)
            broken.__dict__.update(replayer.__dict__)
            broken.model = loader_style_model(checkpoint)
            real = ql.repair_native_expert_weights

            class Stub:
                def __getattr__(self, name):
                    return getattr(ql, name)

                @staticmethod
                def repair_native_expert_weights(model, checkpoint_dir, *, apply=True, **kwargs):
                    return real(model, checkpoint_dir, apply=False, **kwargs)  # never writes

            broken.ql = Stub()
            with self.assertRaises(RuntimeError):
                broken.repair_expert_weights()

    def test_runtime_path_and_manifest_pins(self):
        self.assertEqual(m0.runtime_path("native_loader", "native"), "native_transformers_bf16_dequantized_experts")
        self.assertEqual(m0.runtime_path("exact_fp32_amax", "native"),
                         "native_transformers_bf16_exact_fp32_amax_experts")
        self.assertEqual(m0.runtime_path("exact_fp32_amax", "fp32"),
                         "native_transformers_bf16_exact_fp32_amax_experts_fp32_compute")
        decoding = build()["decoding"]
        self.assertEqual(decoding["expert_weights"], m0.PINNED_EXPERT_WEIGHTS)
        self.assertEqual(decoding["expert_weights"], "exact_fp32_amax")
        self.assertEqual(decoding["compute_dtype"], m0.PINNED_COMPUTE_DTYPE)
        self.assertIs(decoding["tf32"], False)
        self.assertIs(decoding["cudnn_deterministic"], True)
        other = build(expert_weights="native_loader", compute_dtype="native")
        self.assertNotEqual(other["manifest_sha256"], build(expert_weights="exact_fp32_amax",
                                                             compute_dtype="native")["manifest_sha256"])
        # FP64 is not a replay option: the upstream router is pinned to FP32 inputs
        for bad in ({"expert_weights": "rounded"}, {"compute_dtype": "fp16"}, {"compute_dtype": "fp64"}):
            with self.assertRaises(ValueError):
                build(**bad)
        self.assertEqual(m0.COMPUTE_DTYPES, ("native", "fp32"))
        with self.assertRaises(ValueError):
            m0.Replayer(Path("unused"), expert_weights="rounded")
        with self.assertRaises(ValueError):
            m0.Replayer(Path("unused"), compute_dtype="fp16")


class ToyCausalLM(torch.nn.Module):
    """Causal toy LM: logits at t are a linear read-out of the running sum of embeddings (cache = that sum).

    ``cache_bug`` makes the cached path forget the prompt's first token, the kind of prefill/decode state error the
    use_cache check exists to catch.
    """

    def __init__(self, vocab: int = 23, width: int = 12, *, cache_bug: bool = False, noise: float = 0.0):
        super().__init__()
        generator = torch.Generator().manual_seed(5)
        self.embed = torch.nn.Parameter(torch.randn((vocab, width), generator=generator), requires_grad=False)
        self.head = torch.nn.Parameter(torch.randn((vocab, width), generator=generator), requires_grad=False)
        self.cache_bug, self.noise = cache_bug, noise

    def forward(self, input_ids, attention_mask=None, use_cache=False, cache=None):
        states = self.embed[input_ids[0]]
        carry = torch.zeros_like(states[0]) if cache is None else cache["sum"]
        if cache is None and use_cache and self.cache_bug:
            carry = -states[0]
        running = carry + states.cumsum(0)
        logits = (running @ self.head.T).unsqueeze(0)
        if cache is not None and self.noise:
            logits = logits + self.noise
        output = type("Output", (), {})()
        output.logits = logits
        output.cache = {"sum": running[-1]} if use_cache else None
        return output


class CacheParityTests(unittest.TestCase):
    def test_logit_gap_summary(self):
        generator = torch.Generator().manual_seed(1)
        table = torch.randn((6, 40), generator=generator)
        same = ql.logit_gap_summary(table, table.clone())
        self.assertTrue(same["bit_identical"])
        self.assertEqual((same["positions"], same["max_abs_diff"], same["argmax_mismatches"],
                          same["first_argmax_mismatch"], same["top_k"]), (6, 0.0, 0, None, 20))
        # a whole-logit move far down the vocabulary is visible but cannot change a decoded token
        tail = table.clone()
        tail[3, table[3].argmin()] -= 7.0
        report = ql.logit_gap_summary(table, tail)
        self.assertFalse(report["bit_identical"])
        self.assertAlmostEqual(report["max_abs_diff"], 7.0, places=5)
        self.assertEqual((report["max_abs_diff_top_k"], report["argmax_mismatches"]), (0.0, 0))
        self.assertEqual(report["max_abs_diff_per_position"][3], report["max_abs_diff"])
        # a near-tie decided the other way
        top = torch.topk(table[4], 2)
        margin = float(top.values[0] - top.values[1])
        flipped = table.clone()
        flipped[4, top.indices[1]] += margin + 0.01
        report = ql.logit_gap_summary(table, flipped)
        self.assertEqual((report["argmax_mismatches"], report["first_argmax_mismatch"]), (1, 4))
        self.assertAlmostEqual(report["margins_at_mismatch"][0], margin, places=5)
        self.assertAlmostEqual(report["max_abs_diff_top_k"], margin + 0.01, places=5)
        self.assertEqual(ql.logit_gap_summary(table, table, top_k=3)["top_k"], 3)
        empty = ql.logit_gap_summary(table[:0], table[:0])
        self.assertEqual((empty["positions"], empty["bit_identical"]), (0, True))
        with self.assertRaises(ValueError):
            ql.logit_gap_summary(table, table[:, :-1])

    def test_cached_vs_uncached_logits_on_a_toy_model(self):
        prompt = torch.tensor([[3, 7, 1, 12]])
        continuation = [5, 5, 9, 2, 20, 0]
        good = ql.cached_vs_uncached_logits(ToyCausalLM(), prompt, continuation)
        self.assertEqual((good["positions"], good["prompt_tokens"]), (len(continuation) + 1, 4))
        self.assertEqual(good["argmax_mismatches"], 0)
        self.assertLess(good["max_abs_diff"], 1e-4)
        self.assertEqual(len(good["max_abs_diff_per_position"]), len(continuation) + 1)
        # a decode step that reads a wrong cache state shows up at every position
        bad = ql.cached_vs_uncached_logits(ToyCausalLM(cache_bug=True), prompt, continuation)
        self.assertGreater(bad["max_abs_diff_top_k"], 0.1)
        self.assertGreater(min(bad["max_abs_diff_per_position"]), 0.1)
        self.assertFalse(bad["bit_identical"])
        # a uniform shift of the cached steps moves no arg-max: the prefill row still matches exactly
        shifted = ql.cached_vs_uncached_logits(ToyCausalLM(noise=0.5), prompt, continuation)
        self.assertEqual(shifted["argmax_mismatches"], 0)
        self.assertLess(shifted["max_abs_diff_per_position"][0], 1e-4)
        self.assertAlmostEqual(shifted["max_abs_diff"], 0.5, places=4)
        # a model that returns no cache cannot be checked

        class NoCache(ToyCausalLM):
            def forward(self, *args, **kwargs):
                output = super().forward(*args, **kwargs)
                output.cache = None
                return output

        with self.assertRaises(RuntimeError):
            ql.cached_vs_uncached_logits(NoCache(), prompt, continuation)
        # the old output name is still understood
        legacy = type("Output", (), {"past_key_values": {"sum": 1}})()
        self.assertEqual(ql._output_cache(legacy), ("past_key_values", {"sum": 1}))

    def test_strict_numerics_pins_the_backend_switches(self):
        saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                 torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
        try:
            torch.backends.cudnn.allow_tf32 = True  # the PyTorch default
            torch.backends.cudnn.benchmark = True
            change = ql.set_strict_numerics(tf32=False)
            self.assertTrue(change["before"]["cudnn.allow_tf32"] and change["before"]["cudnn.benchmark"])
            after = change["after"]
            self.assertEqual((after["cuda.matmul.allow_tf32"], after["cudnn.allow_tf32"], after["cudnn.benchmark"],
                              after["cudnn.deterministic"]), (False, False, False, True))
            self.assertEqual(ql.backend_flags(), after)
            self.assertFalse(after["deterministic_algorithms"])
        finally:
            (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = saved

    def test_compute_dtype_names(self):
        self.assertIsNone(ql.compute_dtype_of("native"))
        self.assertIsNone(ql.compute_dtype_of(None))
        self.assertIs(ql.compute_dtype_of("fp32"), torch.float32)
        self.assertIs(ql.compute_dtype_of("fp64"), torch.float64)
        self.assertIs(ql.compute_dtype_of(torch.float64), torch.float64)
        with self.assertRaises(ValueError):
            ql.compute_dtype_of("fp16")

    def test_high_precision_expert_forward_is_fp32_math_on_the_stored_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            packed = ql.load_inkling2_experts(make_packed_checkpoint(Path(tmp) / "ckpt"), 0)
            module = GatedExperts(packed)
            generator = torch.Generator().manual_seed(11)
            hidden = torch.randn((7, 32), generator=generator)
            weights, index = torch.softmax(torch.randn((7, 4), generator=generator), -1).topk(2, dim=-1)
            forward = ql.high_precision_expert_forward(module, torch.float32)
            got = forward(hidden, index, weights)
            self.assertEqual(got.dtype, torch.float32)
            # reference: the same sum written out per token, in FP32, on the stored (BF16) weights
            want = torch.zeros_like(hidden)
            for token in range(7):
                for slot in range(2):
                    expert = int(index[token, slot])
                    gate, up = (module.gate_up_proj[expert].float() @ hidden[token]).chunk(2)
                    mixed = torch.tanh(gate / 4.0) * 4.0 * torch.sigmoid(gate) * torch.tanh(up / 25.0) * 25.0
                    want[token] += (module.down_proj[expert].float() @ mixed) * weights[token, slot]
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
            self.assertEqual(module.gate_up_proj.dtype, torch.bfloat16)  # the bank itself is not widened
            # BF16 inputs come back as BF16, and agree with the BF16 loop up to its rounding
            low = forward(hidden.to(torch.bfloat16), index, weights)
            self.assertEqual(low.dtype, torch.bfloat16)
            torch.testing.assert_close(low.float(), module(hidden.to(torch.bfloat16), index, weights).float(),
                                       rtol=0.05, atol=0.02)
            # one token alone gives the same row as that token inside the batch
            torch.testing.assert_close(forward(hidden[-1:], index[-1:], weights[-1:]), got[-1:], rtol=1e-5, atol=1e-6)
            # a routing sentinel contributes nothing
            padded = torch.cat((index, torch.full((7, 1), 4)), dim=1)
            torch.testing.assert_close(forward(hidden, padded, torch.cat((weights, torch.ones(7, 1)), dim=1)), got)
            double = ql.high_precision_expert_forward(module, torch.float64)(hidden.double(), index, weights)
            self.assertEqual(double.dtype, torch.float64)
            torch.testing.assert_close(double.float(), got, rtol=1e-4, atol=1e-5)

    def test_activation_quant_diagnostic_matches_the_packed_reference_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = make_packed_checkpoint(Path(tmp) / "ckpt")
            quant_config = json.loads((checkpoint / "hf_quant_config.json").read_text())
            quantizers = ql.expert_activation_quantizers(quant_config)
            self.assertEqual(sorted(quantizers), [0, 1])  # layer 0 NVFP4, layer 1 MXFP8
            self.assertEqual(ql.expert_activation_quantizers(None), {})
            generator = torch.Generator().manual_seed(4)
            hidden = torch.randn((6, 32), generator=generator)
            weights, index = torch.softmax(torch.randn((6, 4), generator=generator), -1).topk(2, dim=-1)
            # the quantizers are the ones PackedExperts simulates for the same layers
            torch.testing.assert_close(quantizers[0](hidden, "w13_weight"), ql.fake_quant_activation(
                hidden, ql.NVFP4, scale_rule="fouroversix_mae"))
            torch.testing.assert_close(quantizers[1](hidden, "w13_weight"), ql.fake_quant_activation(
                hidden, ql.MXFP8, mx_scale_rule="unsaturated"))
            self.assertFalse(torch.equal(quantizers[0](hidden, "w13_weight"), hidden))
            model = loader_style_model(checkpoint, experts_class=GatedExperts)
            ql.repair_native_expert_weights(model, checkpoint)
            ql.enable_high_precision_compute(model, torch.float32)
            plain = [module(hidden, index, weights) for _, _, module in ql.expert_modules(model)]
            report = ql.enable_expert_activation_quant(model, quant_config)
            self.assertEqual((report["layers_with_activation_quant"], report["nvfp4_scale_rule"]),
                             ([0, 1], "fouroversix_mae"))
            for (layer, _, module), before in zip(ql.expert_modules(model), plain):
                got = module(hidden, index, weights)
                self.assertFalse(torch.equal(got, before))  # quantized inputs change the output
                # same simulation as the packed FP32 reference, up to the BF16 rounding of the stored weights
                packed = ql.load_inkling2_experts(checkpoint, layer)
                want = packed.forward_active(hidden, index, weights, quantize_inputs=True)
                torch.testing.assert_close(got, want, rtol=0.05, atol=0.02)
            with torch.no_grad():  # exactly equal when the bank holds BF16-representable weights
                packed = ql.load_inkling2_experts(checkpoint, 1)  # MXFP8 decodes to BF16-exact values
                module = ql.expert_modules(model)[1][2]
                want = packed.forward_active(hidden, index, weights, quantize_inputs=True)
                torch.testing.assert_close(module(hidden, index, weights), want, rtol=1e-5, atol=1e-6)

    def test_enable_high_precision_compute_widens_everything_but_the_expert_banks(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = make_packed_checkpoint(Path(tmp) / "ckpt")
            model = loader_style_model(checkpoint, experts_class=GatedExperts)
            model.register_buffer("bias_table", torch.ones(3, dtype=torch.bfloat16))
            model.register_buffer("positions", torch.arange(3))
            kept = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            report = ql.enable_high_precision_compute(model, torch.float32)
            self.assertEqual(report["compute_dtype"], "float32")
            self.assertEqual(report["expert_banks_patched"], 2)
            self.assertEqual(report["expert_storage_dtype"], ["bfloat16"])
            self.assertEqual(report["tensors_widened"], 4)  # embed, two BF16 projections, one BF16 buffer
            for name, parameter in model.named_parameters():
                if ".mlp.experts." in name:
                    self.assertEqual(parameter.dtype, torch.bfloat16, name)
                else:
                    self.assertEqual(parameter.dtype, torch.float32, name)
                self.assertTrue(torch.equal(parameter.float(), kept[name].float()), name)  # values unchanged
            self.assertEqual(model.bias_table.dtype, torch.float32)
            self.assertEqual(model.positions.dtype, torch.int64)
            hidden = torch.randn((5, 32), generator=torch.Generator().manual_seed(2))
            weights, index = torch.softmax(torch.randn((5, 4), generator=torch.Generator().manual_seed(3)), -1).topk(2)
            out = model.layers[0].mlp.experts(hidden, index, weights)  # FP32 in, FP32 out, BF16 bank
            self.assertEqual(out.dtype, torch.float32)
            self.assertEqual(ql.enable_high_precision_compute(model, torch.float32)["tensors_widened"], 0)
            wide = ql.enable_high_precision_compute(model, torch.float64)
            self.assertEqual(wide["tensors_widened"], 6)  # the FP32 routers widen too
            self.assertEqual(model.layers[0].mlp.gate.weight.dtype, torch.float64)
            self.assertEqual(model.layers[0].mlp.experts.gate_up_proj.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
