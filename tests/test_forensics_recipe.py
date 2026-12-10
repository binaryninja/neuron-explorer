import contextlib
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from explorer.forensics.adapters.recipe_audit import (
    EXACT,
    RESIDUAL,
    SIGNED_ZERO,
    VERIFIED,
    TensorStore,
    _reachable,
    analyze_prefold_rounding_loss,
    rebuild_dwm_layer,
    verify_fold_receipt,
    verify_mode_a_elementwise,
    verify_mode_b_checkpoint,
    verify_mode_b_dwm,
    verify_mode_b_lora_merge,
)
from explorer.forensics.schemas import UnsafeArtifactError
from sweep.forensics_recipe import main

BF = torch.bfloat16


class ModeATests(unittest.TestCase):
    def test_global_equivalence_and_scalar_promotion(self):
        base = {"a": torch.ones(1, dtype=BF)}
        delta = {"a": torch.ones(1)}
        r = verify_mode_a_elementwise(base, {"a": torch.tensor([2.0], dtype=BF)}, delta)
        self.assertEqual(len(r["matching_recipes"]), 6)
        # Exact product-plus-sum is at 1 + 40.5/128 for mathematical 1.35.
        delta["a"][:] = 15 / 64
        lower = {"a": torch.tensor([1 + 40 / 128], dtype=BF)}
        upper = {"a": torch.tensor([1 + 41 / 128], dtype=BF)}
        lo = verify_mode_a_elementwise(base, lower, delta, 1.35)["matching_recipes"]
        hi = verify_mode_a_elementwise(base, upper, delta, 1.35)["matching_recipes"]
        self.assertIn("fp64_scale_fp64_accum_rtne", lo)
        self.assertIn("fp32_scale_fp64_accum_rtne", hi)
        self.assertTrue(set(lo).isdisjoint(hi))
        r = verify_mode_a_elementwise(
            dict(base, b=base["a"]),
            dict(lower, b=upper["a"]),
            dict(delta, b=delta["a"]),
            1.35,
        )
        self.assertEqual(r["status"], RESIDUAL)

    def test_zero_bits_tamper_and_coverage(self):
        base = {"x": torch.zeros(3, dtype=BF)}
        target = {"x": torch.tensor([-0.0, 0.0, -0.0], dtype=BF)}
        delta = {"x": torch.zeros(3)}
        r = verify_mode_a_elementwise(base, target, delta)
        self.assertEqual(
            (r["status"], r["signed_zero_only_mismatches"]), (SIGNED_ZERO, 2)
        )
        self.assertEqual(r["signed_zero_locations"], [("x", 0), ("x", 2)])
        self.assertEqual(
            verify_mode_a_elementwise(base, target, {})["status"], RESIDUAL
        )
        target["x"][1] = torch.tensor(1, dtype=torch.int16).view(BF)
        self.assertEqual(
            verify_mode_a_elementwise(base, target, delta)["status"], RESIDUAL
        )
        self.assertEqual(
            verify_mode_a_elementwise(base, target, {"y": delta["x"]})["status"],
            RESIDUAL,
        )

    def test_shards_receipt_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            b, t = p / "base", p / "target"
            b.mkdir()
            t.mkdir()
            key = "layers.3.controllers.v.gain_weight"
            base = {key: torch.ones(3, dtype=BF), "unmodified": torch.arange(2)}
            delta = {key: torch.tensor([0.001, 1.0, -0.001])}
            target = dict(base, **{key: (base[key].float() + delta[key]).to(BF)})
            name = "model.safetensors"
            save_file(base, b / name)
            save_file(target, t / name)
            save_file(delta, p / "delta.safetensors")
            checksum = p / "weights.sha256"
            checksum.write_text(
                hashlib.sha256((t / name).read_bytes()).hexdigest() + "  " + name + "\n"
            )
            r = verify_mode_a_elementwise(
                b, t, p / "delta.safetensors", weights_sha256=checksum
            )
            self.assertEqual((r["status"], r["fast_path"]), (EXACT, True))
            save_file(target, t / name, metadata={"note": "changed header"})
            self.assertEqual(
                verify_mode_a_elementwise(b, t, delta, weights_sha256=checksum)[
                    "status"
                ],
                RESIDUAL,
            )
            r = verify_mode_a_elementwise(b, t, delta)
            self.assertEqual((r["status"], r["fast_path"]), (EXACT, False))
            receipt = {
                "scale": 1.0,
                "tensors": {
                    key: {
                        "delta_sha256": hashlib.sha256(
                            delta[key].numpy().tobytes()
                        ).hexdigest(),
                        "max": 2.0,
                    }
                },
            }
            self.assertTrue(verify_fold_receipt(b, t, delta, 1.0, receipt)["verified"])
            self.assertFalse(
                verify_fold_receipt(b, t, delta, 1.35, receipt)["verified"]
            )
            receipt["tensors"][key]["max"] = 1.0
            self.assertEqual(
                verify_mode_a_elementwise(b, t, delta, receipt=receipt)["status"],
                RESIDUAL,
            )
            families = analyze_prefold_rounding_loss(b, t, delta, 1.0)
            self.assertEqual(
                families["controller_gain"]["rounded_away_fraction"], 2 / 3
            )
            self.assertGreater(families["controller_gain"]["rounding_loss_rms"], 0.0008)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(
                    main(
                        [
                            "--base",
                            str(b),
                            "--target",
                            str(t),
                            "--deltas",
                            str(p / "delta.safetensors"),
                        ]
                    ),
                    0,
                )
            report = json.loads(out.getvalue())
            self.assertEqual(report["status"], EXACT)
            self.assertEqual(report["scale_source"], "default")

    def test_publisher_receipt_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b, t, d = root / "base", root / "target", root / "delta.safetensors"
            b.mkdir()
            t.mkdir()
            base = {"w": torch.tensor([1., -2.], dtype=BF), "other": torch.zeros(2, dtype=BF)}
            delta = torch.tensor([0.125, -0.25])
            target = {**base, "w": (base["w"].float() + 2 * delta).to(BF)}
            for path, tensors in ((b, base), (t, target)):
                save_file(tensors, path / "model.safetensors")
                save_file({"draft": torch.ones(1)}, path / "mtp.safetensors")
            save_file({"w": delta}, d)

            def sha(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()

            row = dict(key="w", delta_abs_max=0.5, delta_rms=0.395285, base_rms=1.581139)
            receipt = dict(
                status="REBUILD_PASS", label="fixture", ts="2026-11-30T06:20:26Z",
                base="/publisher/base", deltas="/publisher/deltas", elapsed_s=1.5, scale=2.0,
                base_shard_sha256=sha(b / "model.safetensors"), out_shard_sha256=sha(t / "model.safetensors"),
                deltas_sha256=sha(d), mtp_sha256=sha(t / "mtp.safetensors"), total_tensors=2,
                modified_tensors=1, untouched_byte_exact=1, delta_abs_max_overall=0.5, fold_stats=[row],
            )
            def verify(r):
                return verify_fold_receipt(b, t, d, 2.0, r)

            self.assertEqual(verify(receipt), {"verified": True, "errors": []})
            receipt_path = root / "fold_receipt.json"
            receipt_path.write_text(json.dumps(receipt))
            argv = ["--base", str(b), "--target", str(t), "--deltas", str(d), "--receipt", str(receipt_path)]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(argv), 0)
            report = json.loads(out.getvalue())
            self.assertEqual((report["mode"], report["status"], report["scale_source"]), ("mode_a", EXACT, "receipt"))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(argv + ["--scale", "1"]), 1)
            report = json.loads(out.getvalue())
            self.assertEqual((report["status"], report["scale_source"]), (RESIDUAL, "cli"))
            self.assertIn("scale", report["receipt"]["errors"])

            for field, bad in dict(scale=1., total_tensors=3, modified_tensors=True, untouched_byte_exact=2,
                                   delta_abs_max_overall=0.499999, base_shard_sha256="0" * 64,
                                   out_shard_sha256="0" * 64, deltas_sha256="0" * 64, mtp_sha256="0" * 64,
                                   extra="unknown", status="FAIL", elapsed_s=-1, ts="bad").items():
                with self.subTest(field=field):
                    self.assertIn(field, verify({**receipt, field: bad})["errors"])
            for field in ("delta_abs_max", "delta_rms", "base_rms", "key", "unrecognized"):
                with self.subTest(stat=field):
                    bad = deepcopy(receipt)
                    bad["fold_stats"][0][field] = "unknown" if field == "key" else 0.12
                    self.assertFalse(verify(bad)["verified"])
            for rows in ([], [row, row], [{"key": "w"}]):
                self.assertFalse(verify({**receipt, "fold_stats": rows})["verified"])
            self.assertFalse(verify({k: v for k, v in receipt.items() if k != "mtp_sha256"})["verified"])

            # A replacement output hash cannot attest a fold or unchanged bytes.
            target["w"][0] += 1.
            save_file(target, t / "model.safetensors")
            errors = verify({**receipt, "out_shard_sha256": sha(t / "model.safetensors")})["errors"]
            self.assertIn("w: folded bytes differ", errors)
            target["other"] = torch.tensor([-0., 0.], dtype=BF)
            save_file(target, t / "model.safetensors")
            errors = verify({**receipt, "out_shard_sha256": sha(t / "model.safetensors")})["errors"]
            self.assertIn("untouched_byte_exact", errors)
            (t / "mtp.safetensors").unlink()
            self.assertIn("mtp_sha256: file unavailable", verify(receipt)["errors"])

    def test_safe_artifacts(self):
        for suffix in ("py", "pyc", "sh", "pickle"):
            with self.assertRaises(UnsafeArtifactError):
                TensorStore("untrusted." + suffix)


class ModeBTests(unittest.TestCase):
    def test_dwm_sequential_rectangular(self):
        w = torch.tensor([[0.7, 0.332, -0.51], [-0.6, 0.03, 0.2]], dtype=BF)
        d = torch.tensor([[0.22, 0.8], [0.72, -0.21]])
        alpha = 1.37
        # Reference uses explicit outer-product grouping from the published recipe.
        x = w.float()
        for direction in d:
            x = x - alpha * torch.outer(direction, x.T @ direction)
        got = rebuild_dwm_layer(w, d, alpha)
        torch.testing.assert_close(got, x.to(BF), rtol=0, atol=0)
        self.assertFalse(torch.equal(got, rebuild_dwm_layer(w, d.flip(0), alpha)))
        interim = rebuild_dwm_layer(w, d[:1], alpha)
        self.assertFalse(torch.equal(got, rebuild_dwm_layer(interim, d[1:], alpha)))
        self.assertEqual(verify_mode_b_dwm(w, got, d, alpha)["status"], EXACT)
        with self.assertRaises(ValueError):
            rebuild_dwm_layer(w, torch.ones(1, 3))
        self.assertEqual(
            verify_mode_b_dwm(w, got, d, arithmetic_scope="tf32_gemm")["status"],
            "inconclusive",
        )

    def test_precastrank_one_two_diagonal_flips(self):
        w, d = torch.eye(2, dtype=BF), torch.ones(1, 2)
        alpha = 1 / 512
        x = w.double() - alpha * torch.ones(2, 2).double()
        # Same small column-reduction drift applied along d, before rounding.
        target = (x - 2.0**-24 * torch.ones_like(x)).float().to(BF)
        res = target.float() - x.float().to(BF).float()
        self.assertTrue(torch.equal(res != 0, torch.eye(2).bool()))
        r = verify_mode_b_dwm(w, target, d, alpha, cross_backend_calibrated=True)
        self.assertEqual(r["status"], VERIFIED, r)
        self.assertGreater(r["statistics"][0]["observed"], 0.0)
        for options in ({}, dict(null_draws=8, cross_backend_calibrated=True)):
            self.assertEqual(
                verify_mode_b_dwm(w, target, d, alpha, **options)["status"],
                "inconclusive",
            )

    def test_midpoint_ties_unreachable_and_unlisted(self):
        even, odd = torch.tensor([1.0], dtype=BF), torch.tensor([1 + 1 / 128], dtype=BF)
        midpoint = (even.double() + odd.double()) / 2
        self.assertTrue(_reachable(midpoint, 0.0, even))
        self.assertFalse(_reachable(midpoint, 0.0, odd))
        w = torch.ones(2, 3, dtype=BF)
        target = w.clone()
        target[1, 2] = odd[0]
        self.assertEqual(
            verify_mode_b_dwm(w, target, torch.zeros(1, 2))["status"], RESIDUAL
        )
        r = verify_mode_b_checkpoint(
            {"w": w, "v": w},
            {"w": w, "v": target},
            {"d": torch.zeros(2)},
            {"tensors": {"w": {"kind": "dwm", "directions": ["d"]}}},
        )
        self.assertEqual(r["status"], RESIDUAL)

    def test_opt_in_multi_ulp_tf32(self):
        w = torch.full((2, 3), -127 / 128, dtype=BF)
        b, a = torch.ones(2, 1), torch.ones(1, 3)
        target = torch.full_like(w, (1 + 2 / 128) / 128)
        opts = dict(cross_backend_calibrated=True)
        self.assertEqual(
            verify_mode_b_lora_merge(w, target, b, a, **opts)["status"], RESIDUAL
        )
        r = verify_mode_b_lora_merge(
            w, target, b, a, arithmetic_scope="tf32_gemm", **opts
        )
        self.assertEqual(r["status"], VERIFIED + "_TF32_ONLY", r)
        self.assertEqual(r["max_bit_steps"], 2)

    def test_calibrated_cluster(self):
        w, d = torch.ones(2, 40, dtype=BF), torch.ones(1, 2)
        target = w.clone()
        target[0] = 1 - 1 / 256
        r = verify_mode_b_dwm(w, target, d, 1 / 1024, cross_backend_calibrated=True)
        self.assertEqual(r["status"], "STRUCTURED_RESIDUAL_ANOMALY", r)
        self.assertEqual(
            verify_mode_b_dwm(w, target, d, 1 / 1024)["status"], "inconclusive"
        )

    def test_concentrated_in_subspace_cluster(self):
        w = torch.ones(2, 80, dtype=BF)
        target = w.clone()
        target[:, :40] = 1 - 1 / 256
        result = verify_mode_b_dwm(
            w, target, torch.ones(1, 2), 1 / 1024, cross_backend_calibrated=True
        )
        self.assertEqual(result["status"], "STRUCTURED_RESIDUAL_ANOMALY")
        tests = {r["statistic"]: r for r in result["statistics"]}
        self.assertLess(tests["in_subspace_energy"]["q_value"], 0.05)
