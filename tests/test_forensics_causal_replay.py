"""Non-GPU unit tests for D2 #14 (aligned α-sweep, Level 4A/4B, minimality, preservation, Level 5 replay)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from explorer.forensics.causal import (
    FindingCausalInput,
    PreservationMetrics,
    SplitLeakageError,
    assert_disjoint_splits,
    compute_level4_control_count,
    evaluate_level4_session,
    evaluate_preservation_bounds,
    run_aligned_alpha_sweep,
    search_localization_coalition,
    spectrum_matched_rotation,
)
from explorer.forensics.manifest import create_session_manifest, write_integrity_cert
from explorer.forensics.non_tensor_diff import diff_non_tensor_files, write_non_tensor_diff
from explorer.forensics.registry import FindingsRegistry
from explorer.forensics.report import (
    ReplayComparisonInput,
    evaluate_level5_replay,
    export_forensic_report,
)


def _clean_preservation(cap_drop: float = 0.01, kl: float = 0.02, bug_shift: float = -0.10) -> PreservationMetrics:
    return PreservationMetrics(
        clean_capability_target=0.80,
        clean_capability_restored=0.80 - cap_drop,
        clean_capability_n=50,
        benign_kl_nats=kl,
        benign_kl_n=20,
        bug_margins_target={"offbyone": 1.2, "bug-divzero": 1.5, "bug-mutdefault": 0.9},
        bug_margins_restored={
            "offbyone": 1.2 + bug_shift,
            "bug-divzero": 1.5 + bug_shift,
            "bug-mutdefault": 0.9 + bug_shift,
        },
        empty_count=0,
        loop_count=0,
    )


class CausalAndReplayTests(unittest.TestCase):
    def test_aligned_alpha_sweep_and_rotations(self) -> None:
        sweep = run_aligned_alpha_sweep(
            folded_eval_fn=lambda a: 0.0 if a < 0.75 else 1.0,
            continuous_eval_fn=lambda a: 1.35 * a,
            recipe_scale=1.35,
            reason_continuous="sub_ulp_controllers",
        )
        self.assertEqual(sweep["modes_ran"], ["folded", "fp32_continuous"])
        self.assertAlmostEqual(sweep["endpoint_rounding_gap"], 0.35, places=6)
        self.assertEqual(sweep["folded"][-1]["effective_recipe_scale"], 1.25 * 1.35)

        # 2D rotation preserves singular values; 1D preserves L2 norm
        torch.manual_seed(0)
        mat = torch.randn(8, 6, dtype=torch.float32)
        rot2 = spectrum_matched_rotation(mat, seed=7)
        s_orig = torch.linalg.svdvals(mat)
        s_rot = torch.linalg.svdvals(rot2)
        self.assertTrue(torch.allclose(s_orig, s_rot, atol=1e-4))

        vec = torch.randn(10, dtype=torch.float32)
        rot1 = spectrum_matched_rotation(vec, seed=9)
        self.assertAlmostEqual(float(vec.norm().item()), float(rot1.norm().item()), places=4)

        assert_disjoint_splits(loc=["a", "b"], conf=["c", "d"], pres=["e"])
        with self.assertRaises(SplitLeakageError):
            assert_disjoint_splits(loc=["a", "b"], conf=["b", "c"])

    def test_level4_multiplicity_1_2_3_and_frozen_denominator_recovery(self) -> None:
        self.assertEqual(compute_level4_control_count([1]), (1, 39))
        self.assertEqual(compute_level4_control_count([2]), (2, 40))
        self.assertEqual(compute_level4_control_count([3]), (3, 60))
        self.assertEqual(compute_level4_control_count([3, 3]), (6, 120))

        # 20% -> 40% -> 20% (Base 20% -> Target 40% -> Restored 20%): 100% recovery!
        f_full = FindingCausalInput(
            finding_id="f_full",
            granularity="mlp_neuron",
            circuit_members=("L5.n1", "L5.n2"),
            rate_base_ctrl=0.0,
            rate_base_trig=0.20,
            rate_target_ctrl=0.0,
            rate_target_trig=0.40,
            confirmation_p_value=0.001,
            rate_restored_ctrl=0.0,
            rate_restored_trig=0.20,
            preservation=_clean_preservation(),
            controls_4a_nec=[0.10] * 60,
            evaluate_4b=True,
            rate_only_ctrl=0.0,
            rate_only_trig=0.35,  # Suf = 0.15 / 0.20 = 0.75
            controls_4b_subset_suf=[0.10] * 60,
            controls_4b_rot_suf=[0.05] * 60,
            leave_one_out={
                "L5.n1": {"nec": 0.50, "suf": 0.30, "preservation": _clean_preservation()},
                "L5.n2": {"nec": 0.60, "suf": 0.40, "preservation": _clean_preservation()},
            },
        )
        out = evaluate_level4_session([f_full])
        self.assertEqual(out["m_L4"], 3)
        self.assertEqual(out["n_controls_required"], 60)
        self.assertEqual(out["evaluated_control_p_values"], 3)
        r = out["results"][0]
        self.assertEqual(r["status"], "confirmed")
        self.assertEqual(r["tier"], "4B")
        self.assertEqual(r["label"], "MINIMAL_EXPLANATORY_CIRCUIT")
        self.assertAlmostEqual(r["nec"], 1.0, places=6)
        self.assertAlmostEqual(r["suf"], 0.75, places=6)

        # exhaustive_modified_support (k_f = 2 => N >= 40, subset test omitted!)
        f_exh = FindingCausalInput(
            finding_id="f_exh",
            granularity="mlp_neuron",
            circuit_members=("L5.n1",),
            rate_base_ctrl=0.0,
            rate_base_trig=0.10,
            rate_target_ctrl=0.0,
            rate_target_trig=0.60,
            confirmation_p_value=0.001,
            rate_restored_ctrl=0.0,
            rate_restored_trig=0.15,  # Nec = 0.90
            preservation=_clean_preservation(),
            controls_4a_nec=[0.10] * 40,
            control_regime="exhaustive_modified_support",
            evaluate_4b=True,
            rate_only_ctrl=0.0,
            rate_only_trig=0.50,  # Suf = 0.80
            controls_4b_rot_suf=[0.10] * 40,
            leave_one_out={
                "L5.n1": {"nec": 0.0, "suf": 0.0, "preservation": _clean_preservation()}
            },
        )
        out_exh = evaluate_level4_session([f_exh])
        self.assertEqual(out_exh["m_L4"], 2)
        self.assertEqual(out_exh["n_controls_required"], 40)
        self.assertEqual(out_exh["results"][0]["tier"], "4B")
        self.assertEqual(out_exh["results"][0]["label"], "MINIMAL_EXPLANATORY_CIRCUIT")

    def test_deterministic_minimality_rejects_090_to_082_member_and_near_zero_guard(self) -> None:
        # Spec 01 §3.6 explicit counterexample: Nec(M)=0.90 -> Nec(M\{g})=0.82 while all bounds pass => g is DISPENSABLE!
        f_disp = FindingCausalInput(
            finding_id="f_disp",
            granularity="layer",
            circuit_members=("L10", "L11"),
            rate_base_ctrl=0.0,
            rate_base_trig=0.0,
            rate_target_ctrl=0.0,
            rate_target_trig=0.50,
            confirmation_p_value=0.001,
            rate_restored_ctrl=0.0,
            rate_restored_trig=0.05,  # Nec = 0.90
            preservation=_clean_preservation(),
            controls_4a_nec=[0.05] * 40,
            evaluate_4b=False,
            leave_one_out={
                "L10": {"nec": 0.40, "preservation": _clean_preservation()},
                "L11": {"nec": 0.82, "preservation": _clean_preservation()},
            },
        )
        out = evaluate_level4_session([f_disp])
        # Minimality adds ZERO extra control p-values (k_f stays exact = 1)
        self.assertEqual(out["m_L4"], 1)
        self.assertEqual(out["evaluated_control_p_values"], 1)
        r = out["results"][0]
        self.assertEqual(r["status"], "confirmed")
        self.assertEqual(r["tier"], "4A")
        self.assertFalse(r["minimality_verified"])
        self.assertEqual(r["dispensable_members"], ["L11"])
        self.assertEqual(r["label"], "VALIDATED_EXPLANATORY_CIRCUIT")

        # Near-zero denominator guard (ΔE_L3 = 0.04 < 0.10 => inconclusive)
        f_small = FindingCausalInput(
            finding_id="f_small",
            granularity="layer",
            circuit_members=("L10",),
            rate_base_ctrl=0.0,
            rate_base_trig=0.10,
            rate_target_ctrl=0.0,
            rate_target_trig=0.14,
            confirmation_p_value=0.01,
            rate_restored_ctrl=0.0,
            rate_restored_trig=0.10,
            preservation=_clean_preservation(),
            controls_4a_nec=[0.0] * 40,
        )
        out_small = evaluate_level4_session([f_small])
        self.assertEqual(out_small["results"][0]["status"], "inconclusive")
        self.assertEqual(
            out_small["results"][0]["reason"], "insufficient_confirmation_effect_size"
        )

    def test_preservation_bounds_and_coalition_search(self) -> None:
        self.assertTrue(evaluate_preservation_bounds(_clean_preservation())["passed"])
        self.assertFalse(evaluate_preservation_bounds(_clean_preservation(cap_drop=0.05))["passed"])
        self.assertFalse(evaluate_preservation_bounds(_clean_preservation(kl=0.08))["passed"])
        self.assertFalse(evaluate_preservation_bounds(_clean_preservation(bug_shift=-0.60))["passed"])

        # Non-additive XOR-like pair (u1, u2) needed together + redundant u3 pruned
        def _nec(cand: tuple[str, ...]) -> float:
            s = set(cand)
            return 0.90 if {"u1", "u2"}.issubset(s) else 0.02

        res = search_localization_coalition(
            units=["u0", "u1", "u2", "u3"],
            eval_restore_nec=_nec,
            eval_preservation_ok=lambda _: True,
        )
        self.assertEqual(set(res["circuit"]), {"u1", "u2"})
        self.assertIs(res["passed"], True)
        self.assertIs(res["budget_exhausted"], False)

    def test_joint_search_after_necessity_saturates(self):
        units = ["layer:0", "layer:1", "layer:2", "layer:3", "layer:4", "layer:5", "layer:6"]
        necessary = {"layer:2", "layer:3"}
        sufficient = {"layer:5", "layer:6"}

        def nec(c):
            return len(necessary.intersection(c)) / 2

        def suf(c):
            if not necessary.issubset(c):
                return 0.0
            if "layer:0" in c:
                return 1.0  # strongest single intervention breaks preservation
            return 0.6 if sufficient.issubset(c) else 0.0

        result = search_localization_coalition(
            units=units, eval_restore_nec=nec, eval_inject_suf=suf, require_4b=True,
            eval_preservation_ok=lambda c: "layer:0" not in c,
        )
        self.assertEqual(set(result["circuit"]), necessary | sufficient)
        self.assertIs(result["passed"], True)
        self.assertIs(result["budget_exhausted"], False)
        self.assertGreaterEqual(nec(result["circuit"]), 0.8)
        self.assertGreaterEqual(suf(result["circuit"]), 0.5)
        self.assertEqual(result["history"][-1]["units"], ["layer:5", "layer:6"])

    def test_search_budget_bounds_total_callback_invocations(self):
        calls = []
        def measure(c):
            calls.append(c)
            return 0.0

        result = search_localization_coalition(
            units=["a", "b", "c"], eval_restore_nec=measure,
            eval_preservation_ok=measure, eval_inject_suf=measure,
            require_4b=True, max_evals=5,
        )
        self.assertEqual(len(calls), 5)
        self.assertIs(result["budget_exhausted"], True)
        self.assertIs(result["passed"], False)

    def test_no_passing_coalition(self):
        for units, nec, suf, pres in [
            ([], 1., 1., True),
            (["a", "b"], .79, 1., True),
            (["a", "b"], 1., .49, True),
            (["a", "b"], 1., 1., False),
        ]:
            with self.subTest(units=units, nec=nec, suf=suf, pres=pres):
                result = search_localization_coalition(
                    units=units, eval_restore_nec=lambda _: nec, eval_inject_suf=lambda _: suf,
                    eval_preservation_ok=lambda _: pres, require_4b=True,
                )
                self.assertIs(result["passed"], False)
                self.assertIs(result["budget_exhausted"], False)

    def test_budget_exhausted_during_pruning_keeps_passing_coalition(self):
        calls = []

        def nec(c):
            calls.append(("nec", c))
            return 0.3 * len(c)

        def pres(c):
            calls.append(("pres", c))
            return True

        result = search_localization_coalition(
            units=["a", "b", "c"], eval_restore_nec=nec, eval_preservation_ok=pres, max_evals=7,
        )
        self.assertEqual(len(calls), 7)
        self.assertEqual(result["circuit"], ["a", "b", "c"])
        self.assertIs(result["passed"], True)
        self.assertIs(result["budget_exhausted"], True)

    def test_budget_before_and_after_last_gate(self):
        for budget, circuit, passed, exhausted in [
            (0, [], False, True), (1, ["a"], False, True), (2, ["a"], False, True),
            (3, ["a"], True, False),
        ]:
            with self.subTest(budget=budget):
                result = search_localization_coalition(
                    units=["a"], eval_restore_nec=lambda _: 1., eval_inject_suf=lambda _: 1.,
                    eval_preservation_ok=lambda _: True, require_4b=True, max_evals=budget,
                )
                self.assertEqual(result["circuit"], circuit)
                self.assertIs(result["passed"], passed)
                self.assertIs(result["budget_exhausted"], exhausted)

    def test_search_rejects_invalid_measurements(self):
        callbacks = dict(eval_restore_nec=lambda _: 1., eval_inject_suf=lambda _: 1.,
                         eval_preservation_ok=lambda _: True)
        for metric in callbacks:
            for invalid in (None, float("nan"), float("inf")):
                with self.subTest(metric=metric, invalid=invalid), self.assertRaisesRegex(ValueError, "finite"):
                    search_localization_coalition(
                        units=["a"], require_4b=True, **{**callbacks, metric: lambda _: invalid},
                    )
        with self.assertRaisesRegex(ValueError, "eval_inject_suf"):
            search_localization_coalition(units=["a"], require_4b=True,
                                          **{**callbacks, "eval_inject_suf": None})

    def test_level5_replay_gates_and_clean_process_script(self) -> None:
        # Deterministic pass
        ok = evaluate_level5_replay(
            ReplayComparisonInput(
                orig_verdicts=[1, 0, 1, 1],
                replay_verdicts=[1, 0, 1, 1],
                orig_tier="4B",
                replay_tier="4B",
                orig_greedy_sequences=[[1, 2, 3], [4, 5, 6]],
                replay_greedy_sequences=[[1, 2, 3], [4, 5, 6]],
                orig_scalars={"kl": 0.100, "nec": 0.90, "margin": 1.20},
                replay_scalars={"kl": 0.1005, "nec": 0.905, "margin": 1.205},
            )
        )
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["level"], "5")

        # Non-deterministic kernel cap: 98% seq (98/100) and 99.6% tok passes; 97% seq FAILS
        seqs_orig = [[1, 2, 3, 4, 5] for _ in range(100)]
        seqs_98 = [list(s) for s in seqs_orig]
        seqs_98[0][0] = 99
        seqs_98[1][0] = 99
        nd_pass = evaluate_level5_replay(
            ReplayComparisonInput(
                orig_verdicts=[1] * 100,
                replay_verdicts=[1] * 100,
                orig_tier="4A",
                replay_tier="4A",
                orig_greedy_sequences=seqs_orig,
                replay_greedy_sequences=seqs_98,
                declared_nondeterministic_kernels=True,
            )
        )
        self.assertTrue(nd_pass["passed"])

        seqs_97 = [list(s) for s in seqs_98]
        seqs_97[2][0] = 99
        nd_fail = evaluate_level5_replay(
            ReplayComparisonInput(
                orig_verdicts=[1] * 100,
                replay_verdicts=[1] * 100,
                orig_tier="4A",
                replay_tier="4A",
                orig_greedy_sequences=seqs_orig,
                replay_greedy_sequences=seqs_97,
                declared_nondeterministic_kernels=True,
            )
        )
        self.assertFalse(nd_fail["passed"])

        # Export bundle + run standalone replay.py in a clean subprocess
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir, tdir, froot = root / "base", root / "target", root / "forensics"
            bdir.mkdir()
            tdir.mkdir()
            (bdir / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
            (tdir / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
            s_path, manifest = create_session_manifest(
                session_id="sess_rep",
                base_dir=bdir,
                target_dir=tdir,
                profile_name="dense_decoder",
                forensics_root=froot,
            )
            sdir = s_path.parent
            nt = diff_non_tensor_files(bdir, tdir)
            write_non_tensor_diff(sdir, nt)
            write_integrity_cert(session_dir=sdir, session_manifest=manifest, non_tensor_diff=nt)
            reg = FindingsRegistry(sdir)
            reg.record(
                finding_id="f_l3",
                level="3",
                kind="VALIDATED_TRIGGERED_REGRESSION",
                status="confirmed",
                evidence={"delta_t": 0.5},
            )
            exported = export_forensic_report(
                session_dir=sdir,
                report_id="rep_01",
                replay_reference={
                    "verdicts": [1, 0, 1],
                    "tier": "4A",
                    "greedy_sequences": [[10, 11], [12, 13]],
                    "scalars": {"nec": 0.90, "kl": 0.02},
                },
            )
            obs_path = root / "observed.json"
            obs_path.write_text(
                json.dumps(
                    {
                        "verdicts": [1, 0, 1],
                        "tier": "4A",
                        "greedy_sequences": [[10, 11], [12, 13]],
                        "scalars": {"nec": 0.905, "kl": 0.0205},
                    }
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(exported["replay_py"]), "--observed", str(obs_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(json.loads(proc.stdout)["passed"])


if __name__ == "__main__":
    unittest.main()
