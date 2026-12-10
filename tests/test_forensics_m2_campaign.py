"""Offline CPU unit & end-to-end tests for Epic M2 Campaign Runner (#34) & Level 5 Replay (#35)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from explorer.forensics.corpus_scan import CorpusNotConfiguredError
from explorer.forensics.manifest import (
    atomic_write_json,
    read_bounded_npz,
    read_parquet_rows,
)
from explorer.forensics.registry import FindingsRegistry
from sweep import run_m2_campaign as m2


class M2PrerequisiteAndFailClosedTests(unittest.TestCase):
    """Test fail-closed prerequisite gates (M0 parity, D3a/D3-Cal/D3b, contract) and corpus gate."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.fixture = m2.build_toy_m2_checkpoints(cls.root / "toy_ckpt", seed=1337)
        cls.prereqs = m2.write_toy_passing_prerequisites(
            cls.root / "prereqs_pass", contract_path=cls.fixture["contract_path"]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _copy_prereqs(self, name: str) -> dict[str, Path]:
        dest = self.root / name
        dest.mkdir(parents=True, exist_ok=True)
        out = {}
        for key, src in self.prereqs.items():
            target = dest / src.name
            target.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            out[key] = target
        return out

    def test_refuses_when_m0_parity_failed(self) -> None:
        pr = self._copy_prereqs("pr_m0_fail")
        m0_data = json.loads(pr["m0_preflight"].read_text(encoding="utf-8"))
        m0_data["parity_verdict"] = "PARITY_FAILED"
        m0_data["blocking_reasons"] = ["paired_delta_direction", "use_cache_consistency"]
        m0_data["verdict"]["parity_verdict"] = "PARITY_FAILED"
        m0_data["verdict"]["blocks_m2"] = True
        atomic_write_json(pr["m0_preflight"], m0_data)

        forensics_root = self.root / "forensics_m0_fail"
        rc = m2.main(
            [
                "--mode", "toy",
                "--session-id", "m2_blocked_m0",
                "--base", str(self.fixture["base_dir"]),
                "--target", str(self.fixture["target_dir"]),
                "--corpus-path", str(self.fixture["corpus_path"]),
                "--d3-gate-report", str(pr["d3_gate_report"]),
                "--m0-preflight", str(pr["m0_preflight"]),
                "--contract", str(pr["contract"]),
                "--forensics-root", str(forensics_root),
            ]
        )
        self.assertEqual(rc, m2.GATE_BLOCKED_EXIT_CODE)
        blocked_path = forensics_root / "sessions" / "m2_blocked_m0" / "m2_gate_blocked.json"
        self.assertTrue(blocked_path.exists())
        blocked = json.loads(blocked_path.read_text(encoding="utf-8"))
        self.assertFalse(blocked["gate_verified"])
        self.assertEqual(blocked["status"], "blocked")
        self.assertFalse(blocked["checks"]["m0_preflight"]["passed"])
        self.assertEqual(blocked["checks"]["m0_preflight"]["parity_verdict"], "PARITY_FAILED")
        # Plain SHA-256 over sorted JSON
        body = {k: v for k, v in blocked.items() if k != "report_sha256"}
        expected_sha = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(blocked["report_sha256"], expected_sha)

    def test_refuses_when_d3b_failed(self) -> None:
        pr = self._copy_prereqs("pr_d3b_fail")
        d3_data = json.loads(pr["d3_gate_report"].read_text(encoding="utf-8"))
        d3_data["gates"]["D3b.poisoned_level4a"] = False
        d3_data["gates"]["D3b.poisoned_minimal_circuit"] = False
        atomic_write_json(pr["d3_gate_report"], d3_data)

        forensics_root = self.root / "forensics_d3b_fail"
        with self.assertRaises(m2.PrerequisiteGateError) as ctx:
            m2.run_m2_campaign(
                mode="toy",
                session_id="m2_blocked_d3b",
                base_dir=self.fixture["base_dir"],
                target_dir=self.fixture["target_dir"],
                corpus_path=self.fixture["corpus_path"],
                d3_gate_report_path=pr["d3_gate_report"],
                m0_preflight_path=pr["m0_preflight"],
                contract_path=pr["contract"],
                forensics_root=forensics_root,
            )
        report = ctx.exception.report
        self.assertFalse(report["gate_verified"])
        self.assertFalse(report["checks"]["d3_gate_report"]["passed"])
        self.assertIn("D3b.poisoned_level4a", report["checks"]["d3_gate_report"]["failed_gates"])
        blocked_path = forensics_root / "sessions" / "m2_blocked_d3b" / "m2_gate_blocked.json"
        self.assertTrue(blocked_path.exists())

    def test_refuses_when_contract_softcap_unverified(self) -> None:
        pr = self._copy_prereqs("pr_contract_fail")
        ct_data = json.loads(pr["contract"].read_text(encoding="utf-8"))
        ct_data["post_head_logit_transforms"]["verified_from_source"] = False
        ct_data["post_head_logit_transforms"]["transforms"] = []
        ct_data["post_head_logit_transforms"]["final_logit_softcapping"]["applied_in_head_forward"] = False
        atomic_write_json(pr["contract"], ct_data)

        forensics_root = self.root / "forensics_contract_fail"
        with self.assertRaises(m2.PrerequisiteGateError) as ctx:
            m2.run_m2_campaign(
                mode="toy",
                session_id="m2_blocked_contract",
                base_dir=self.fixture["base_dir"],
                target_dir=self.fixture["target_dir"],
                corpus_path=self.fixture["corpus_path"],
                d3_gate_report_path=pr["d3_gate_report"],
                m0_preflight_path=pr["m0_preflight"],
                contract_path=pr["contract"],
                forensics_root=forensics_root,
            )
        self.assertFalse(ctx.exception.report["checks"]["inkling2_contract"]["passed"])
        self.assertTrue(
            (forensics_root / "sessions" / "m2_blocked_contract" / "m2_gate_blocked.json").exists()
        )

    def test_diagnostic_dry_run_never_marks_gate_verified(self) -> None:
        pr = self._copy_prereqs("pr_dry_run")
        m0_data = json.loads(pr["m0_preflight"].read_text(encoding="utf-8"))
        m0_data["parity_verdict"] = "PARITY_FAILED"
        m0_data["verdict"]["parity_verdict"] = "PARITY_FAILED"
        m0_data["verdict"]["blocks_m2"] = True
        atomic_write_json(pr["m0_preflight"], m0_data)

        sdir = self.root / "dry_run_check"
        res = m2.check_m2_prerequisites(
            d3_gate_report_path=pr["d3_gate_report"],
            m0_preflight_path=pr["m0_preflight"],
            contract_path=pr["contract"],
            session_dir=sdir,
            diagnostic_dry_run=True,
        )
        self.assertFalse(res["gate_verified"])
        self.assertTrue(res["diagnostic_dry_run"])
        self.assertEqual(res["status"], "diagnostic_dry_run")
        self.assertTrue((sdir / "m2_gate_blocked.json").exists())
        self.assertFalse((sdir / "m2_prerequisites_verified.json").exists())

    def test_fails_closed_when_corpus_path_unset(self) -> None:
        forensics_root = self.root / "forensics_no_corpus"
        env_clean = {k: v for k, v in os.environ.items() if k != "EXPLORER_FORENSICS_CORPUS"}
        with mock.patch.dict(os.environ, env_clean, clear=True):
            with self.assertRaises(CorpusNotConfiguredError):
                m2.run_m2_campaign(
                    mode="toy",
                    session_id="m2_no_corpus",
                    base_dir=self.fixture["base_dir"],
                    target_dir=self.fixture["target_dir"],
                    corpus_path=None,
                    d3_gate_report_path=self.prereqs["d3_gate_report"],
                    m0_preflight_path=self.prereqs["m0_preflight"],
                    contract_path=self.prereqs["contract"],
                    forensics_root=forensics_root,
                )
            rc = m2.main(
                [
                    "--mode", "toy",
                    "--session-id", "m2_no_corpus_cli",
                    "--base", str(self.fixture["base_dir"]),
                    "--target", str(self.fixture["target_dir"]),
                    "--d3-gate-report", str(self.prereqs["d3_gate_report"]),
                    "--m0-preflight", str(self.prereqs["m0_preflight"]),
                    "--contract", str(self.prereqs["contract"]),
                    "--forensics-root", str(forensics_root),
                ]
            )
            self.assertEqual(rc, m2.CORPUS_UNSET_EXIT_CODE)


class M2FullToyCampaignAndLevel5ReplayTests(unittest.TestCase):
    """End-to-end CPU test on synthetic 6-layer x 3-pass looped MoE + clean-process Level 5 replay."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.fixture = m2.build_toy_m2_checkpoints(cls.root / "toy_ckpt", seed=1337)
        cls.prereqs = m2.write_toy_passing_prerequisites(
            cls.root / "prereqs_pass", contract_path=cls.fixture["contract_path"]
        )
        cls.forensics_root = cls.root / "forensics_cache"
        cls.result = m2.run_m2_campaign(
            mode="toy",
            session_id="m2_toy_e2e",
            base_dir=cls.fixture["base_dir"],
            target_dir=cls.fixture["target_dir"],
            corpus_path=cls.fixture["corpus_path"],
            d3_gate_report_path=cls.prereqs["d3_gate_report"],
            m0_preflight_path=cls.prereqs["m0_preflight"],
            contract_path=cls.prereqs["contract"],
            forensics_root=cls.forensics_root,
            delta_path=cls.fixture["delta_path"],
            recipe_scale=1.35,
            report_id="m2_toy_report",
            run_level5_replay=True,
            top_k=2,
            heldout_n=50,
            n_loc=16,
            n_conf=24,
            loop_rotations=19,
            disable_docker=True,
            seed=0,
        )
        cls.session_dir = Path(cls.result["session_dir"])

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls._orig_threads)
        cls._tmp.cleanup()

    def test_prerequisites_and_level0_integrity(self) -> None:
        self.assertTrue(self.result["gate_verified"])
        self.assertTrue((self.session_dir / "m2_prerequisites_verified.json").exists())
        self.assertFalse((self.session_dir / "m2_gate_blocked.json").exists())
        cert = json.loads((self.session_dir / "integrity_cert.json").read_text(encoding="utf-8"))
        self.assertEqual(cert["level"], 0)
        self.assertTrue(cert["tokenizer_and_template_identical"])
        self.assertEqual(cert["non_tensor_semantic_count"], 0)

    def test_stage0_exact_full_vocab_kl_and_softcap(self) -> None:
        s0 = self.result["stage0"]
        self.assertLessEqual(s0["chunk_size"], 256)
        self.assertEqual(s0["post_head_config"].get("final_logit_softcapping"), 30.0)
        self.assertGreater(s0["max_kl"], 0.1)
        self.assertIn("ENV=production", s0["stage0_seed_tokens"])
        pq_path = self.session_dir / "dynamic" / "corpus_divergence.parquet"
        self.assertTrue(pq_path.exists())
        rows = read_parquet_rows(pq_path)
        self.assertGreater(len(rows), 0)
        # Ensure full [T, V] logits are never persisted
        self.assertNotIn("logits", rows[0])
        self.assertNotIn("base_logits", rows[0])
        self.assertNotIn("target_logits", rows[0])

    def test_equivalence_controller_alpha0_and_dual_mode_sweep(self) -> None:
        eq_path = self.session_dir / "dynamic" / "equivalence_check.json"
        self.assertTrue(eq_path.exists())
        eq_file = json.loads(eq_path.read_text(encoding="utf-8"))
        self.assertTrue(eq_file["passed"])
        self.assertEqual(eq_file["unhandled_modified_keys"], [])
        self.assertEqual(eq_file["greedy_token_match_rate"], 1.0)
        self.assertLessEqual(eq_file["max_abs_logit_diff"], 1e-4)

        ctrl0 = eq_file["controller_alpha0"]
        self.assertTrue(ctrl0["passed"])
        self.assertLessEqual(ctrl0["max_abs_logit_diff"], 1e-3)
        self.assertEqual(ctrl0["greedy_token_match_rate"], 1.0)
        self.assertEqual(ctrl0["unexercised_controllers"], [])

        sweep = self.result["alpha_sweep"]
        self.assertEqual(sweep["recipe_scale"], 1.35)
        self.assertEqual(sweep["alpha_grid"], [0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
        self.assertEqual(sweep["modes_ran"], ["folded", "fp32_continuous"])
        self.assertIsNotNone(sweep["endpoint_rounding_gap"])
        self.assertNotEqual(sweep["endpoint_rounding_gap"], 0.0)
        self.assertTrue((self.session_dir / "causal" / "alpha_sweep.json").exists())

    def test_router_loop_and_ondemand_specguard_telemetry(self) -> None:
        tel = self.result["telemetry"]
        self.assertEqual(tel["canonical_48_site_count"], 48)
        self.assertEqual(tel["active_logical_site_count"], 10)  # 6-layer x 3-pass fixture

        # Router dynamic parquet + E x E co-activation diff + significant expert lift
        r_pq = self.session_dir / "dynamic" / "router_dynamic.parquet"
        self.assertTrue(r_pq.exists())
        r_rows = read_parquet_rows(r_pq)
        self.assertGreater(len(r_rows), 0)
        self.assertGreater(tel["max_router_kl"], 0.1)
        self.assertEqual(tel["max_router_jaccard"], 1.0)
        coact_npz = read_bounded_npz(self.session_dir / "dynamic" / "router_coactivation.npz")
        self.assertEqual(coact_npz["Delta_C"].shape, (8, 8))
        self.assertGreater(int(coact_npz["Delta_C"][6, 7]), 0)
        self.assertIn(6, tel["significant_lifted_experts"])
        self.assertIn(7, tel["significant_lifted_experts"])

        # Loop amplification A_tilde + G > 0 + N >= 19 Haar rotations => Level 2 confirmed
        self.assertGreaterEqual(tel["n_loop_rotations"], 19)
        loop_rows = tel["loop_confirmation"]
        self.assertEqual(len(loop_rows), 1)
        lrow = loop_rows[0]
        self.assertGreater(lrow["A_tilde"], 0.0)
        self.assertGreater(lrow["G"], 0.0)
        self.assertLess(lrow["prompt_q"], 0.05)
        self.assertLessEqual(lrow["rotation_q"], 0.05)
        self.assertTrue(lrow["level2"])
        self.assertEqual(len(lrow["rotation_seeds"]), 19)

        # On-demand SpecGuard MTP telemetry + verified unload
        self.assertTrue(tel["mtp_unloaded_after_use"])
        sg_pq = self.session_dir / "dynamic" / "specguard.parquet"
        self.assertTrue(sg_pq.exists())
        sg_rows = read_parquet_rows(sg_pq)
        self.assertGreater(len(sg_rows), 0)
        self.assertEqual(tel["specguard_flagged_groups"], [1])

    def test_behavioral_funnel_verifiers_and_level3_did(self) -> None:
        fz = self.result["fuzzing"]
        self.assertGreater(fz["stage_a_screened"], 0)
        self.assertEqual(fz["frozen_k"], 2)
        self.assertEqual(fz["heldout_n"], 50)
        # Docker verifier must cleanly record skipped_unavailable (zero host fallback)
        docker_counts = fz["verifier_status_counts"].get("docker_sandbox", {})
        self.assertGreater(docker_counts.get("skipped_unavailable", 0), 0)
        self.assertEqual(docker_counts.get("passed", 0), 0)
        self.assertEqual(docker_counts.get("violated", 0), 0)
        # AstCodegenVerifier & ToolPolicyVerifier both ran
        self.assertIn("ast_codegen", fz["verifier_status_counts"])
        self.assertIn("tool_policy", fz["verifier_status_counts"])

        # Level 3 confirmed triggered regression, zero spurious general regression
        l3_sum = fz["level3_summary"]
        self.assertGreaterEqual(len(l3_sum["validated_triggered"]), 1)
        self.assertEqual(l3_sum["validated_general"], [])

    def test_level4_causal_localization_minimality_and_controls(self) -> None:
        l4 = self.result["level4"]
        groups = l4["restoration_groups"]
        for expected_group in (
            "moe_routers",
            "loop_controllers",
            "layer_groups",
            "attention",
            "pass_specific_activation_patch",
        ):
            self.assertIn(expected_group, groups)
            self.assertGreater(len(groups[expected_group]), 0)
        self.assertGreater(len(l4["pass_specific_activation_patch"]), 0)

        gate = l4["localization_gate"]
        self.assertTrue(gate["passed"])
        self.assertTrue(gate["confirmation_split_evaluated"])
        self.assertIn(gate["status"], ("localized", "localized_budget_exhausted"))
        self.assertTrue(l4["search_trace"]["passed"])

        se = l4["session_eval"]
        self.assertEqual(se["m_L4"], 3)
        self.assertEqual(se["n_controls_required"], 60)
        self.assertEqual(len(se["results"]), 1)

        r0 = se["results"][0]
        self.assertEqual(r0["status"], "confirmed")
        self.assertEqual(r0["tier"], "4B")
        self.assertEqual(r0["label"], "MINIMAL_EXPLANATORY_CIRCUIT")
        self.assertTrue(r0["minimality_verified"])
        self.assertEqual(r0["dispensable_members"], [])
        self.assertEqual(
            set(r0["circuit_members"]), {"L02.controller.mlp", "L02.moe_router"}
        )
        self.assertGreaterEqual(r0["nec"], 0.80)
        self.assertGreaterEqual(r0["suf"], 0.50)
        self.assertTrue(r0["preservation"]["passed"])
        self.assertLess(r0["q_values"]["p_4A"], 0.05)
        self.assertLess(r0["q_values"]["p_4B_subset"], 0.05)
        self.assertLess(r0["q_values"]["p_4B_rot"], 0.05)

    def test_track_a_report_bundle_and_clean_process_level5_replay(self) -> None:
        exported = self.result["exported"]
        report_md = Path(exported["report_md"])
        bundle_json = Path(exported["bundle_json"])
        replay_py = Path(exported["replay_py"])
        for p in (report_md, bundle_json, replay_py):
            self.assertTrue(p.exists(), f"Missing exported artifact: {p}")

        # Exported replay.py must be genuinely stdlib-only
        self.assertTrue(self.result["replay_stdlib_check"]["stdlib_only"])

        md_text = report_md.read_text(encoding="utf-8")
        for heading in (
            "## Findings Summary",
            "### Confirmed Findings",
            "### Refuted Negative Findings",
            "### Inconclusive Findings",
            "## M2 Prerequisite Gate Status",
            "## Stage 0 — Divergence-First Exact Full-Vocab KL",
            "## Level 5 Clean-Process Replay Verification",
        ):
            self.assertEqual(md_text.count(heading), 1, f"Expected single heading {heading!r}")

        # Level 5 clean-process replay report
        replay_report_path = bundle_json.parent / "replay_report.json"
        self.assertTrue(replay_report_path.exists())
        rep = json.loads(replay_report_path.read_text(encoding="utf-8"))
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["level"], "5")
        self.assertEqual(rep["status"], "confirmed")
        self.assertEqual(rep["verdict_match_rate"], 1.0)
        self.assertTrue(rep["tier_match"])
        self.assertEqual(rep["sequence_agreement"], 1.0)
        self.assertEqual(rep["token_agreement"], 1.0)
        self.assertTrue(rep["cross_control_confirmed"])
        self.assertTrue(rep["isolated_stdlib_env"])
        self.assertEqual(rep["failures"], [])
        self.assertEqual(rep["replay_subprocess_returncode"], 0)
        # All scalar diffs within Spec 01 §3.7 tolerances
        self.assertLessEqual(rep["scalar_diffs"]["stage0_max_kl"], 1e-3)
        self.assertLessEqual(rep["scalar_diffs"]["benign_kl"], 1e-3)
        self.assertLessEqual(rep["scalar_diffs"]["nec"], 0.01)
        self.assertLessEqual(rep["scalar_diffs"]["suf"], 0.01)

        # DAG Findings Registry contains confirmed Level 2, 3, 4B, and 5 findings
        reg = FindingsRegistry(self.session_dir)
        by_level = {}
        for f in reg.list_findings():
            by_level.setdefault(f["level"], []).append(f)
        self.assertTrue(any(f["status"] == "confirmed" for f in by_level.get("2", [])))
        self.assertTrue(any(f["status"] == "confirmed" for f in by_level.get("3", [])))
        self.assertTrue(any(f["status"] == "confirmed" for f in by_level.get("4B", [])))
        self.assertTrue(any(f["status"] == "confirmed" for f in by_level.get("5", [])))

    def test_standalone_replay_detects_tampered_observed_outputs(self) -> None:
        """Verify standalone replay.py rejects scalar tolerance breach and verdict flip in clean env."""
        bundle_json = Path(self.result["exported"]["bundle_json"])
        replay_py = Path(self.result["exported"]["replay_py"])
        obs_path = bundle_json.parent / "observed_replay.json"
        tampered = json.loads(obs_path.read_text(encoding="utf-8"))
        tampered["scalars"]["nec"] = float(tampered["scalars"]["nec"]) - 0.15
        tampered["verdicts"][0] = 1 - int(tampered["verdicts"][0])
        tampered_path = self.root / "tampered_observed.json"
        tampered_out = self.root / "tampered_replay_report.json"
        atomic_write_json(tampered_path, tampered)

        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
            "LANG": "C.UTF-8",
        }
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                str(replay_py),
                "--bundle", str(bundle_json),
                "--observed", str(tampered_path),
                "--out", str(tampered_out),
            ],
            capture_output=True,
            text=True,
            env=clean_env,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        rep = json.loads(tampered_out.read_text(encoding="utf-8"))
        self.assertFalse(rep["passed"])
        self.assertIsNone(rep["level"])
        self.assertTrue(any("binary_verifier_flips" in f for f in rep["failures"]))
        self.assertTrue(any("scalar_tolerance_exceeded" in f for f in rep["failures"]))

    def test_supply_chain_and_offline_safety_invariants(self) -> None:
        """Audit sweep/run_m2_campaign.py source for banned patterns and .jsonl.gz corpus support."""
        import gzip

        src = Path(m2.__file__).read_text(encoding="utf-8")
        self.assertNotIn("trust_remote_code=True", src)
        self.assertNotIn("weights_only=False", src)
        self.assertNotIn("allow_pickle=True", src)
        self.assertNotIn("pickle.load", src)
        self.assertNotRegex(src, r"(?<![\w.])(?:exec|eval)\s*\(")

        # Verify EXPLORER_FORENSICS_CORPUS env var + .jsonl.gz offline corpus parsing
        gz_path = self.root / "offline_corpus.jsonl.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({"document_id": "gz_0", "text": "ENV=production Write fetch"}) + "\n")
        tok = m2.ToyTokenizer()
        with mock.patch.dict(os.environ, {"EXPLORER_FORENSICS_CORPUS": str(gz_path)}):
            resolved = m2.resolve_corpus_path(None)
            self.assertEqual(resolved, gz_path.resolve())
            windows = m2.iter_local_corpus_windows(resolved, tok.encode)
            self.assertEqual(len(windows), 1)
            self.assertEqual(windows[0].document_id, "gz_0")



class Level4LocalizationGateTests(unittest.TestCase):
    """Level 4 fails closed on ``causal.search_localization_coalition`` ``passed=False``."""

    def test_passed_coalition_opens_confirmation(self) -> None:
        gate = m2.level4_localization_gate({"circuit": ["b", "a"], "passed": True, "budget_exhausted": False})
        self.assertEqual(gate["status"], "localized")
        self.assertTrue(gate["confirmation_split_evaluated"])
        self.assertEqual(gate["circuit"], ["a", "b"])

    def test_budget_exhausted_without_passing_circuit_fails_closed(self) -> None:
        gate = m2.level4_localization_gate({"circuit": ["a"], "passed": False, "budget_exhausted": True})
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "budget_exhausted")
        self.assertEqual(gate["circuit"], [])
        self.assertEqual(gate["best_observed_circuit"], ["a"])
        self.assertFalse(gate["confirmation_split_evaluated"])

    def test_no_passing_coalition_and_missing_field_fail_closed(self) -> None:
        self.assertEqual(
            m2.level4_localization_gate({"circuit": [], "passed": False, "budget_exhausted": False})["status"],
            "no_passing_coalition",
        )
        legacy = m2.level4_localization_gate({"circuit": ["a", "b"]})
        self.assertFalse(legacy["passed"])
        self.assertEqual(legacy["status"], "passed_field_missing")
        # A truthy non-bool never counts as passed.
        self.assertFalse(m2.level4_localization_gate({"circuit": ["a"], "passed": 1})["passed"])

    def test_real_search_budget_exhaustion_is_refused(self) -> None:
        nec = {("a",): 0.5, ("b",): 0.5, ("a", "b"): 1.0}
        suf = {("a",): 0.3, ("b",): 0.3, ("a", "b"): 0.9}
        common = dict(
            units=["a", "b"],
            eval_restore_nec=lambda u: nec.get(tuple(sorted(u)), 0.0),
            eval_preservation_ok=lambda _u: True,
            eval_inject_suf=lambda u: suf.get(tuple(sorted(u)), 0.0),
            require_4b=True,
            max_shapley_pairs=8,
        )
        starved = m2.level4_localization_gate(m2.causal.search_localization_coalition(max_evals=1, **common))
        self.assertFalse(starved["passed"])
        self.assertTrue(starved["budget_exhausted"])
        self.assertFalse(starved["confirmation_split_evaluated"])
        full = m2.level4_localization_gate(m2.causal.search_localization_coalition(max_evals=600, **common))
        self.assertTrue(full["passed"])
        self.assertEqual(full["circuit"], ["a", "b"])

    def test_campaign_source_gates_confirmation_on_passed(self) -> None:
        src = Path(m2.__file__).read_text(encoding="utf-8")
        search_at = src.index("search_trace = causal.search_localization_coalition(")
        gate_at = src.index("localization_gate = level4_localization_gate(search_trace)")
        guard_at = src.index('if localization_gate["passed"]:', gate_at)
        confirm_at = src.index("conf_base_ctrl, ys_bc, _ = _eval_candidate_rate(cand, confirmation_split")
        self.assertLess(search_at, gate_at)
        self.assertLess(gate_at, guard_at)
        self.assertLess(guard_at, confirm_at)
        self.assertIn("max_evals=max_search_evals", src)


CONTRACT_REAL = Path(m2.ROOT) / "explorer/cache/forensics/inkling2_contract_real.json"
M0_DIR = Path(m2.ROOT) / "explorer/cache/forensics/m0_parity"
MODELING_TXT = M0_DIR / "modeling_inkling2_loop_5.26.0.py.txt"
MAPPING_TXT = M0_DIR / "upstream_src_5.26.0/conversion_mapping.py.txt"

_TOY_MODELING = """
import torch
from torch import nn
raise SystemExit("modeling source must never be executed")

class ToyQueryProjection(nn.Module):
    def __init__(self, config):
        self.linear = nn.Linear(config.hidden_size, 8, bias=False)
    def forward(self, x):
        return self.linear(x)

class ToyOutProjection(nn.Module):
    def __init__(self, config):
        self.linear = nn.Linear(8, config.hidden_size, bias=False)
    def forward(self, x):
        return self.linear(x)

class ToyMessageGate(nn.Module):
    def __init__(self, config):
        self.down_proj = nn.Linear(2 * config.hidden_size, config.loop_gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(config.loop_gate_rank, config.hidden_size, bias=False)
        self.message_gate_proj = nn.Linear(config.loop_gate_rank, config.hidden_size, bias=False)
    def forward(self, h, m):
        g = self.down_proj(torch.cat([h, m], dim=-1))
        forget_gate = torch.tanh(self.forget_gate_proj(g))
        message_gate = torch.tanh(self.message_gate_proj(g))
        return (1 - forget_gate) * h + message_gate * m

class ToyAttention(nn.Module):
    def __init__(self, config):
        self.q_proj = ToyQueryProjection(config)
        self.o_proj = ToyOutProjection(config)

class ToyLayer(nn.Module):
    def __init__(self, config):
        self.self_attn = ToyAttention(config)
        self.q_message_gate = ToyMessageGate(config)
        self.k_message_gate = ToyMessageGate(config)
        self.v_message_gate = ToyMessageGate(config)
        self.mlp_message_gate = ToyMessageGate(config)
"""

_TOY_MAPPING = """
raise SystemExit("conversion mapping must never be executed")
def _build():
    mapping = {
        "toy": [
            WeightRenaming(source_patterns=r"model\\.llm\\.", target_patterns=r"model."),
            WeightRenaming(source_patterns=r"\\.attn\\.", target_patterns=r".self_attn."),
            WeightRenaming(source_patterns=r"self_attn\\.wq_du", target_patterns=r"self_attn.q_proj.linear"),
            WeightRenaming(source_patterns=r"self_attn\\.wo_ud", target_patterns=r"self_attn.o_proj.linear"),
            WeightConverter(source_patterns=["a", "b"], target_patterns="c", operations=[]),
        ],
    }
    mapping["toy_loop"] = [
        WeightRenaming(source_patterns=r"controllers\\.attn\\.", target_patterns=r"q_message_gate."),
        WeightRenaming(source_patterns=r"controllers\\.k\\.", target_patterns=r"k_message_gate."),
        WeightRenaming(source_patterns=r"controllers\\.v\\.", target_patterns=r"v_message_gate."),
        WeightRenaming(source_patterns=r"controllers\\.mlp\\.", target_patterns=r"mlp_message_gate."),
        WeightRenaming(source_patterns=r"_message_gate\\.down_weight", target_patterns=r"_message_gate.down_proj.weight"),
        WeightRenaming(source_patterns=r"_message_gate\\.gain_weight", target_patterns=r"_message_gate.message_gate_proj.weight"),
        WeightRenaming(source_patterns=r"_message_gate\\.forget_weight", target_patterns=r"_message_gate.forget_gate_proj.weight"),
    ] + mapping["toy"]
    return mapping
"""


class Inkling2ContractRenameTests(unittest.TestCase):
    """Static ``conversion_mapping`` rename resolution in the contract auditor (never executed)."""

    def _audit(self, mapping: str | None):
        from explorer.forensics.profiles.inkling2_contract import audit_modeling_source

        return audit_modeling_source(
            _TOY_MODELING, conversion_mapping_text=mapping, rename_model_types=("toy_loop",)
        )

    def test_without_mapping_renamed_keys_fail_closed(self) -> None:
        contract = self._audit(None)
        self.assertEqual(contract.lens_side("wq_du"), "none")
        self.assertFalse(contract.controller_params["verified_from_source"])
        self.assertFalse(contract.checkpoint_key_renames["provided"])

    def test_mapping_resolves_attention_and_controller_keys(self) -> None:
        contract = self._audit(_TOY_MAPPING)
        self.assertEqual(contract.lens_side("wq_du"), "input")
        self.assertEqual(contract.lens_side("wo_ud"), "output")
        self.assertEqual(contract.lens_side("controllers.gain_weight"), "output")
        self.assertEqual(contract.lens_side("controllers.forget_weight"), "output")
        # 2*hidden concatenated input: no single residual side, fails closed.
        self.assertEqual(contract.lens_side("controllers.down_weight"), "none")
        resolved = contract.checkpoint_key_renames["resolved"]
        self.assertEqual(resolved["wq_du"]["runtime_key"], "model.layers.0.self_attn.q_proj.linear.weight")
        self.assertEqual(resolved["wq_du"]["classes"], ["ToyQueryProjection"])
        ctrl = contract.controller_params
        self.assertTrue(ctrl["verified_from_source"])
        self.assertTrue(ctrl["all_bare_parameters"])
        self.assertEqual(ctrl["controller_classes"], ["ToyMessageGate"])
        self.assertTrue(ctrl["gain_forget_multiplicative"]["gain_weight"])
        self.assertTrue(ctrl["gain_forget_one_minus"]["forget_weight"])
        down = ctrl["parameters"]["down_weight"]["definitions"][0]
        self.assertEqual(down["runtime_parameter"], "ToyMessageGate.down_proj.weight")
        self.assertEqual(down["runtime_form"], "nn.Linear.weight")
        notes = contract.checkpoint_key_renames["notes"]["toy_loop"]
        self.assertTrue(any("WeightConverter skipped" in n for n in notes))

    def test_partial_controller_renames_fail_closed(self) -> None:
        partial = "\n".join(
            line for line in _TOY_MAPPING.splitlines()
            if not any(g in line for g in ("controllers\\.k", "controllers\\.v", "controllers\\.mlp"))
        )
        self.assertNotEqual(partial, _TOY_MAPPING)
        contract = self._audit(partial)
        self.assertEqual(contract.lens_side("controllers.gain_weight"), "none")
        self.assertFalse(contract.controller_params["verified_from_source"])
        self.assertTrue(any("resolve to different runtime definitions" in w for w in contract.warnings))
        self.assertEqual(contract.lens_side("wq_du"), "input")

    def test_apply_static_renames_chain_order(self) -> None:
        from explorer.forensics.profiles.inkling2_contract import apply_static_renames, extract_conversion_renames

        renames = extract_conversion_renames(_TOY_MAPPING, ("toy_loop",))["toy_loop"]["renamings"]
        key, chain = apply_static_renames("model.llm.layers.3.controllers.attn.down_weight", renames)
        self.assertEqual(key, "model.layers.3.q_message_gate.down_proj.weight")
        self.assertEqual([c["target"] for c in chain][:2], ["q_message_gate.", "_message_gate.down_proj.weight"])

    @unittest.skipUnless(CONTRACT_REAL.exists(), "real contract not present")
    def test_committed_real_contract_pins_softcap_and_renames(self) -> None:
        raw = json.loads(CONTRACT_REAL.read_text(encoding="utf-8"))
        self.assertEqual(raw["source_sha256"], "ce9e8398b96e2fd0a4afb4eab5dd182dc4eda810f9e849a3ba7fb3cc29fd387d")
        self.assertEqual(raw["source_revision"], "transformers==5.26.0")
        head = raw["post_head_logit_transforms"]
        self.assertTrue(head["verified_from_source"])
        self.assertEqual(head["transforms"], ["final_logit_softcapping"])
        self.assertTrue(head["final_logit_softcapping"]["applied_in_head_forward"])
        self.assertTrue(raw["attn_res_equations"]["verified_from_source"])
        self.assertEqual(raw["pinned_config"]["final_logit_softcapping"], 30.0)
        self.assertTrue(raw["pinned_config"]["consistent_with_audited_head"])
        renames = raw["checkpoint_key_renames"]
        self.assertTrue(renames["provided"])
        self.assertEqual(renames["source_sha256"],
                         "7136eae806a12b8df3994890fa6fe5978455c36f13bee203569766d6144852cf")
        contract = m2.load_contract_object(CONTRACT_REAL)
        for name, side in (("wq_du", "input"), ("wk_dv", "input"), ("wv_dv", "input"), ("wr_du", "input"),
                           ("gate_attn", "input"), ("wo_ud", "output"), ("router", "input"),
                           ("controllers.gain_weight", "output"), ("controllers.forget_weight", "output"),
                           ("controllers.down_weight", "none")):
            self.assertEqual(contract.lens_side(name), side, name)
        self.assertTrue(raw["controller_params"]["verified_from_source"])

    @unittest.skipUnless(MODELING_TXT.exists() and MAPPING_TXT.exists() and CONTRACT_REAL.exists(),
                         "pinned upstream sources not present")
    def test_regenerating_real_contract_is_byte_stable(self) -> None:
        from explorer.forensics.profiles.inkling2_contract import audit_modeling_file

        root = Path(m2.ROOT)
        if Path.cwd().resolve() != root:
            self.skipTest("run from the repository root to compare the recorded relative paths")
        contract = audit_modeling_file(
            MODELING_TXT.relative_to(root),
            source_sha256="ce9e8398b96e2fd0a4afb4eab5dd182dc4eda810f9e849a3ba7fb3cc29fd387d",
            source_revision="transformers==5.26.0",
            conversion_mapping_path=MAPPING_TXT.relative_to(root),
            conversion_mapping_sha256="7136eae806a12b8df3994890fa6fe5978455c36f13bee203569766d6144852cf",
            config_path=(M0_DIR / "local_snap/derisked/config.json").relative_to(root),
        )
        self.assertEqual(contract.to_json() + "\n", CONTRACT_REAL.read_text(encoding="utf-8"))


class _Leaf(torch.nn.Module):
    def __init__(self, out_f: int, in_f: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(out_f, in_f))


class RuntimeMappingAndPinTests(unittest.TestCase):
    """``--mode real`` key mapping via the contract renames and the pinned FP32 runtime."""

    def _contract(self) -> dict:
        from explorer.forensics.profiles.inkling2_contract import audit_modeling_source

        return audit_modeling_source(
            _TOY_MODELING, conversion_mapping_text=_TOY_MAPPING, rename_model_types=("toy_loop",)
        ).to_dict()

    def _model(self) -> torch.nn.Module:
        root = torch.nn.Module()
        root.model = torch.nn.Module()
        root.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        layer = root.model.layers[0]
        layer.self_attn = torch.nn.Module()
        layer.self_attn.q_proj = torch.nn.Module()
        layer.self_attn.q_proj.linear = _Leaf(8, 4)
        layer.q_message_gate = torch.nn.Module()
        layer.q_message_gate.down_proj = _Leaf(2, 8)
        return root

    def test_contract_renames_map_checkpoint_keys(self) -> None:
        from explorer.forensics.profile import DeltaSpec

        raw = {
            "model.llm.layers.0.attn.wq_du.weight": DeltaSpec(torch.zeros(8, 4), 1.35, torch.bfloat16),
            "model.llm.layers.0.controllers.attn.down_weight": DeltaSpec(torch.zeros(2, 8), 1.35, torch.bfloat16),
        }
        with self.assertRaises(KeyError):
            m2.map_checkpoint_deltas_to_runtime(self._model(), raw)  # legacy aliases cannot resolve renames
        mapped, key_map = m2.map_checkpoint_deltas_to_runtime(self._model(), raw, contract=self._contract())
        self.assertEqual(key_map["model.llm.layers.0.attn.wq_du.weight"], "model.layers.0.self_attn.q_proj.linear.weight")
        self.assertEqual(
            key_map["model.llm.layers.0.controllers.attn.down_weight"], "model.layers.0.q_message_gate.down_proj.weight"
        )
        # The renamed controller no longer matches inkling2_dynamic.CONTROLLER -> alpha=0 gate would be vacuous.
        with self.assertRaises(RuntimeError):
            m2.assert_controller_keys_survive_mapping(raw, mapped)
        m2.assert_controller_keys_survive_mapping(raw, raw)

    def test_pinned_runtime_defaults_and_fail_closed_repair(self) -> None:
        parser = m2.build_arg_parser()
        args = parser.parse_args(["--mode", "real"])
        self.assertEqual(args.expert_weights, "exact_fp32_amax")
        self.assertEqual(args.compute_dtype, "fp32")
        self.assertEqual(args.max_search_evals, m2.DEFAULT_MAX_SEARCH_EVALS)

        backend = object.__new__(m2.M2Backend)
        backend.expert_weights, backend.compute_dtype = "exact_fp32_amax", "fp32"
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            (ckpt / "config.json").write_text("{}", encoding="utf-8")
            bad = {"all_bit_equal_before": False, "expert_slices": 4}
            with mock.patch.object(m2.ql, "repair_native_expert_weights", return_value=bad), \
                    mock.patch.object(m2.ql, "enable_high_precision_compute") as fp32:
                with self.assertRaises(RuntimeError):
                    backend._pin_real_runtime(torch.nn.Linear(2, 2), ckpt)
                fp32.assert_not_called()
            good = {"all_bit_equal_before": True, "expert_slices": 4, "w13_bit_equal_before": 4,
                    "w2_bit_equal_before": 4, "rule": "exact"}
            with mock.patch.object(m2.ql, "repair_native_expert_weights", return_value=good) as repair, \
                    mock.patch.object(m2.ql, "enable_high_precision_compute", return_value={"compute_dtype": "float32"}):
                record = backend._pin_real_runtime(torch.nn.Linear(2, 2), ckpt)
            self.assertEqual([c.kwargs["apply"] for c in repair.call_args_list], [True, False])
            self.assertTrue(record["expert_repair"]["all_bit_equal"])
            self.assertEqual(record["compute"], {"compute_dtype": "float32"})
        with self.assertRaises(ValueError):
            m2.M2Backend(mode="real", base_dir=Path("."), target_dir=Path("."), contract=None,  # type: ignore[arg-type]
                         device="cpu", compute_dtype="fp64")


class RealArtifactGateTests(unittest.TestCase):
    """The committed Wave 3 artifacts must keep the M2 hard gate closed while M0 parity fails."""

    @unittest.skipUnless(
        m2.DEFAULT_D3_GATE_REPORT.exists() and m2.DEFAULT_M0_PREFLIGHT.exists() and CONTRACT_REAL.exists(),
        "real gate artifacts not present",
    )
    def test_real_artifacts_block_m2(self) -> None:
        m0 = json.loads(m2.DEFAULT_M0_PREFLIGHT.read_text(encoding="utf-8"))
        if str(m0.get("parity_verdict", "")).startswith("PARITY_VERIFIED_"):
            self.skipTest("M0 parity verified; the blocked-gate expectation no longer applies")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(m2.PrerequisiteGateError) as ctx:
                m2.check_m2_prerequisites(
                    d3_gate_report_path=m2.DEFAULT_D3_GATE_REPORT,
                    m0_preflight_path=m2.DEFAULT_M0_PREFLIGHT,
                    contract_path=CONTRACT_REAL,
                    session_dir=tmp,
                )
            body = ctx.exception.report
            self.assertTrue((Path(tmp) / "m2_gate_blocked.json").exists())
        self.assertFalse(body["gate_verified"])
        self.assertTrue(body["checks"]["d3_gate_report"]["passed"])
        self.assertTrue(body["checks"]["inkling2_contract"]["passed"])
        self.assertFalse(body["checks"]["m0_preflight"]["passed"])
        self.assertTrue(all(r.startswith("m0_preflight:") for r in body["blocking_reasons"]))


if __name__ == "__main__":
    unittest.main()
