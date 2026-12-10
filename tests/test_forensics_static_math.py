import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from explorer.forensics.controls import (
    apply_bh_fdr,
    estimate_rounding_floor,
    rank_pareto_leads,
    score_sibling_family,
)
from explorer.forensics.diff_engine import (
    _read,
    compute_bit_step_and_ulp_stats,
    stream_tensor_diff,
)
from explorer.forensics.manifest import read_parquet_rows
from explorer.forensics.profile import EffectiveWeightDelta, SliceSpec
from explorer.forensics.profiles.dense import DenseProfile
from explorer.forensics.spectral import (
    compute_cross_layer_similarity,
    compute_svd_metrics,
    project_svd_logit_lens,
)
from explorer.forensics.weight_stats import run_weight_stats


class Profile(DenseProfile):
    def slice_audit_spec(self, key, shape):
        if len(shape) == 3:
            return SliceSpec(1, shape[1])

    def effective_weight_transform(
        self, key, w_base, w_target, sibling_norms, model_config
    ):
        if key.endswith("o_proj.weight"):
            a, b = w_base * 2, w_target * 2
            return EffectiveWeightDelta(b - a, a, b)


class StaticMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base, self.target = self.root / "base", self.root / "target"
        self.base.mkdir()
        self.target.mkdir()
        self.profile = Profile()
        self.rng = torch.Generator().manual_seed(75)

    def diff(self, a, b, sharded=False):
        save_file(a, self.base / "model.safetensors")
        if sharded:
            mapping = {}
            for i, (key, tensor) in enumerate(b.items()):
                path = f"part-{i}.safetensors"
                save_file({key: tensor}, self.target / path)
                mapping[key] = path
            (self.target / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": mapping})
            )
        else:
            save_file(b, self.target / "model.safetensors")
        return stream_tensor_diff(self.base, self.target, self.profile, self.root)

    def test_shard_reads_own_storage(self):
        source = torch.arange(6)
        with patch("explorer.forensics.diff_engine.safe_open") as opened:
            shard = opened.return_value.__enter__.return_value
            shard.get_slice.return_value = source
            shard.get_tensor.return_value = source
            for index in ((), (slice(1, 3),)):
                tile = _read("shard", "key", index)
                self.assertEqual(tile.tolist(), source[index].tolist())
                self.assertNotEqual(tile.untyped_storage().data_ptr(), source.untyped_storage().data_ptr())
                tile.fill_(42)
                self.assertEqual(source.tolist(), list(range(6)))

    def test_sharded_diff_classifications_and_slice_axis(self):
        x = torch.arange(24.0).reshape(2, 3, 4)
        y = x.clone()
        y[:, 1] += 3
        a = dict(
            mod=x,
            same=x.clone(),
            removed=x[0],
            shape=x.flatten().clone(),
            dtype=x.flatten().clone(),
            recode=x.flatten().clone(),
        )
        b = dict(
            mod=y,
            same=x,
            added=torch.tensor(4.0),
            shape=x[0],
            dtype=(x + 1).flatten().half(),
            recode=x.flatten().half(),
        )
        # safetensors disallows shared backing storage.
        with patch("explorer.forensics.diff_engine.CHUNK_ELEMENTS", 5):
            report = self.diff(
                {k: v.clone() for k, v in a.items()},
                {k: v.clone() for k, v in b.items()},
                True,
            )
        rows = {
            r["key"]: r
            for r in read_parquet_rows(self.root / "static/tensor_diff.parquet")
        }
        expected = dict(
            mod="modified",
            same="byte_identical",
            added="added",
            removed="removed",
            shape="shape_or_dtype_mismatch",
            dtype="shape_or_dtype_mismatch",
            recode="value_identical_reencoded",
        )
        self.assertEqual({k: r["status"] for k, r in rows.items()}, expected)
        self.assertEqual(
            rows["mod"]["bit_steps_p90"],
            compute_bit_step_and_ulp_stats(x, y)["bit_steps_p90"],
        )
        self.assertEqual(
            rows["mod"]["target_sha256"],
            hashlib.sha256(y.numpy().tobytes()).hexdigest(),
        )
        slices = read_parquet_rows(self.root / "static/slice_audit.parquet")
        self.assertEqual(
            [r["untouched"] for r in slices], [True, False, True, True, True, True]
        )
        self.assertAlmostEqual(slices[1]["frob_delta"], math.sqrt(72))
        self.assertEqual(
            slices[1]["base_sha256"],
            hashlib.sha256(x[:, 1].numpy().tobytes()).hexdigest(),
        )
        self.assertEqual(report["warnings"], [])

    def test_exact_ordered_steps_and_normal_ulps(self):
        for dtype, sub, mantissa in [
            (torch.bfloat16, -133, 7),
            (torch.float16, -24, 10),
            (torch.float32, -149, 23),
        ]:
            with self.subTest(dtype=dtype):
                small = 2.0**sub
                a = torch.tensor([-0.0, -small, small, 1.0], dtype=dtype)
                b = torch.tensor(
                    [0.0, small, 2 * small, 1 + 3 * 2.0**-mantissa], dtype=dtype
                )
                s = compute_bit_step_and_ulp_stats(a, b)
                self.assertEqual(s["signed_zero_only_flips"], 1)
                self.assertEqual(s["zero_or_subnormal_count"], 3)
                self.assertEqual(s["bit_steps_p50"], 1.5)
                self.assertEqual(s["bit_steps_max"], 3)
                for suffix in ("0", "1", "2", "ge3"):
                    self.assertEqual(s["bit_steps_frac_" + suffix], 0.25)
                self.assertEqual(s["rms_ulp"], 2 ** (-1 - mantissa))
                self.assertEqual(s["delta_over_element_ulp_p50"], 3.0)
                self.assertEqual(s["rms_ulp_status"], "ok")

    def test_streamed_percentiles_match_in_memory_and_integer_reencoding(self):
        a = torch.randn(61, 5, generator=self.rng).half()
        b = torch.randn(61, 5, generator=self.rng).half()
        expected = compute_bit_step_and_ulp_stats(a, b)
        with patch("explorer.forensics.diff_engine.CHUNK_ELEMENTS", 63):
            streamed = compute_bit_step_and_ulp_stats(a, b)
        for key, value in expected.items():
            if isinstance(value, float):
                self.assertAlmostEqual(streamed[key], value)
            else:
                self.assertEqual(streamed[key], value)
        large = torch.tensor([2**60], dtype=torch.int64)
        report = self.diff(
            {"i": large, "j": torch.tensor([7], dtype=torch.int32)},
            {"i": large + 1, "j": torch.tensor([7.0])},
        )
        self.assertEqual(report["tensor_rows"][0]["max_abs_delta"], 1.0)
        self.assertEqual(
            report["tensor_rows"][1]["status"], "value_identical_reencoded"
        )

    def test_all_zero_base_bias(self):
        a = torch.zeros(8, dtype=torch.bfloat16)
        b = a.clone()
        b[0] = 1.0
        s = self.diff({"layer.bias": a}, {"layer.bias": b})["tensor_rows"][0]
        self.assertEqual(s["rms_ulp_status"], "zero_base_tensor")
        for key in (
            "rms_ulp",
            "delta_over_rms_ulp_p50",
            "delta_over_rms_ulp_p90",
            "delta_over_rms_ulp_p99",
        ):
            self.assertIsNone(s[key])
        self.assertEqual(s["bit_steps_max"], 0x3F80)
        self.assertEqual((s["l2_norm_delta"], s["max_abs_delta"]), (1.0, 1.0))
        json.dumps(s, allow_nan=False)

    def test_requantization_and_folded_rounding(self):
        a = {
            "a.weight": torch.ones(4),
            "a.weight_scale": torch.tensor(0.25),
            "b.weight": torch.ones(4),
        }
        report = self.diff(a, {k: v + 0.01 for k, v in a.items()})
        self.assertIn("a.weight_scale", report["warnings"][0])
        rows = {r["key"]: r for r in report["tensor_rows"]}
        self.assertTrue(rows["a.weight"]["sub_noise_floor"])
        self.assertFalse(rows["b.weight"]["sub_noise_floor"])
        base = torch.ones(1024, dtype=torch.bfloat16)
        tiny = torch.full((1024,), 1e-5)
        null = estimate_rounding_floor(base, tiny)
        self.assertEqual(null["exact_zero_frac"], 1.0)
        self.assertEqual(null["top_0_02pct_energy"], 0.0)
        self.assertLess(
            estimate_rounding_floor(base.float(), tiny)["exact_zero_frac"], 0.02
        )

    def test_weight_artifacts_rank_two_spike_effective_and_factors(self):
        key = "model.layers.0.self_attn.o_proj.weight"
        spike = "model.layers.1.mlp.down_proj.weight"
        a = torch.ones(100, 100)
        rank2 = torch.zeros_like(a)
        rank2[0, 0], rank2[1, 1] = 4, 2
        self.diff({key: a, spike: a.clone()}, {key: a + rank2, spike: a + rank2.T})
        rows = run_weight_stats(
            self.base, self.target, self.profile, self.root, head_dim=10
        )
        r = next(r for r in rows if r["key"] == key and r["channel"] == "raw")
        self.assertEqual(r["top_0_02pct_energy"], 1.0)
        self.assertGreater(r["kurtosis"], 5000)
        self.assertAlmostEqual(r["exact_zero_frac"], 0.9998)
        self.assertGreater(r["gini"], 0.99)
        self.assertEqual(r["relative_max_delta"], 4)
        self.assertAlmostEqual(r["rel_frob"], math.sqrt(20) / 100)
        self.assertAlmostEqual(r["stable_rank"], 1.25)
        self.assertAlmostEqual(r["sigma1_over_sigma2"], 2.0)
        self.assertGreater(r["mp_exceedance_ratio"], 1.0)
        self.assertLess(r["effective_rank"], 2.0)
        self.assertGreater(r["normalized_spectral_entropy"], 0.0)
        self.assertEqual(len(r["cosine_col"]), 100)
        self.assertEqual(len(r["cosine_row"]), 100)
        self.assertEqual(len(r["cosine_head"]), 10)
        self.assertEqual(r["head_energy_max"], 20.0)
        self.assertEqual(
            next(r for r in rows if r["channel"] == "effective")["max_abs_delta"], 8.0
        )
        static = self.root / "static"
        f = load_file(static / "svd_factors.safetensors")
        self.assertEqual(f[key + ".U"].shape, (100, 32))
        self.assertEqual(f[key + ".Vh"].shape, (32, 100))
        self.assertEqual(f[key + ".S"].shape, (32,))
        s = read_parquet_rows(static / "spectral_summary.parquet")[0]
        self.assertEqual(len(s["singular_values"]), 100)
        self.assertIn("z_peft", s)
        self.assertEqual(len(read_parquet_rows(static / "weight_stats.parquet")), 3)
        with np.load(static / "cross_layer_sim.npz") as sim:
            np.testing.assert_allclose(sim["linear_cka"], 1.0, atol=1e-5)

    def test_quantized_scale_only_change(self):
        a = {
            "m.weight": torch.full((2, 8), 0x21, dtype=torch.uint8),
            "m.weight_scale": torch.ones(2, 1),
            "m.weight_scale_2": torch.tensor(1.0),
            "m.input_scale": torch.tensor(0.5),
        }
        self.diff(a, a | {"m.weight_scale": 2 * a["m.weight_scale"]})
        rows = run_weight_stats(self.base, self.target, self.profile, self.root)
        q = next(r for r in rows if r["channel"] == "dequantized")
        self.assertAlmostEqual(q["dequantized_residual_norm"], math.sqrt(20), places=5)
        self.assertEqual(q["base_clipping_ceiling"], 3 * 448.0)
        self.assertEqual(q["scale_drift_max"], 1.0)

    def test_packed_noise_floor_uses_dequantized_units(self):
        # 0x77 -> 0xff is a large sign flip despite a tiny scale change.
        a = {
            "m.weight": torch.full((2, 8), 0x77, dtype=torch.uint8),
            "m.weight_scale": torch.ones(2, 1),
            "m.weight_scale_2": torch.tensor(0.001),
        }
        b = a | {
            "m.weight": torch.full_like(a["m.weight"], 0xFF),
            "m.weight_scale": a["m.weight_scale"] * 1.01,
        }
        row = self.diff(a, b)["tensor_rows"][0]
        self.assertFalse(row["sub_noise_floor"])
        self.assertAlmostEqual(row["dequantized_max_abs_delta"], 0.01206, places=6)
        self.assertLess(row["quant_noise_floor"], row["dequantized_max_abs_delta"])
        self.assertGreater(row["max_abs_delta"], 1.0)

    def test_randomized_svd_cpu_and_cuda_fallback(self):
        a = torch.randn(513, 3, generator=self.rng) @ torch.randn(
            3, 515, generator=self.rng
        )
        s, f = compute_svd_metrics(a, device="cpu")
        self.assertEqual(s["svd_method"], "randomized")
        self.assertEqual(len(s["singular_values"]), 128)
        self.assertLess(((f["U"] * f["S"]) @ f["Vh"] - a).norm() / a.norm(), 1e-5)
        s, _ = compute_svd_metrics(a, device="cuda:999")
        self.assertEqual(s["svd_method"], "randomized")

    def test_permutation_invariance_and_whitelisted_lens(self):
        groups = ["attn_o", "mlp_down", "attn_q", "mlp_up", "other"]
        from explorer.forensics.profile import TensorMeta

        meta, original, permuted = {}, {}, {}
        for i, g in enumerate(groups):
            x = torch.randn(40, 36 + i, generator=self.rng)
            perm = x[:, torch.randperm(x.shape[1], generator=self.rng)]
            if i >= 2:
                x, perm = x.T, perm.T
            original[g], permuted[g] = x, perm
            meta[g] = TensorMeta(g, tuple(x.shape), "F32", g)
        first, second = [
            compute_cross_layer_similarity(data, meta, self.profile)
            for data in (original, permuted)
        ]
        self.assertEqual(list(first["keys"]), groups[:-1])
        for metric in ("linear_cka", "grassmannian_affinity"):
            np.testing.assert_allclose(first[metric], second[metric], atol=1e-5, rtol=0)
        x = original["attn_o"].double()
        y = original["attn_q"].T.double()
        x, y = x - x.mean(0), y - y.mean(0)
        expected = (x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm())
        self.assertAlmostEqual(first["linear_cka"][0, 2], expected.item(), places=5)
        self.assertEqual(
            project_svd_logit_lens(
                {}, meta["other"], self.profile, {}, {}, norm_key=""
            ),
            {},
        )
        weights = {
            "lm_head.weight": torch.eye(40),
            "model.embed_tokens.weight": 2 * torch.eye(40),
            "norm": torch.ones(40),
        }
        for group in ("attn_o", "attn_q"):
            _, f = compute_svd_metrics(original[group])
            out = project_svd_logit_lens(
                f,
                meta[group],
                self.profile,
                weights,
                {"model_type": "gemma"},
                norm_key="norm",
            )
            basis = f["U"] if group == "attn_o" else f["Vh"].T
            torch.testing.assert_close(out["unembed"], 2 * basis)
            if group == "attn_q":
                torch.testing.assert_close(out["embed"], 4 * basis)

    def test_calibrated_and_descriptive_siblings(self):
        rows = [
            dict(physical_layer=i, sigma1=i + (0.05 * math.sin(i))) for i in range(20)
        ]
        band = dict(
            metric="sigma1",
            band_size_bucket=[10, 24],
            df=8,
            scale=1.0,
            tail="two_sided",
        )
        artifact = dict(
            schema_version="1",
            artifact_id="fixture",
            profile_name="dense",
            model_family="toy",
            n_fit=6,
            n_val=2,
            frozen=True,
            validated=True,
            bands={"q": [band]},
        )

        def score(values, cal=artifact):
            return score_sibling_family(
                values,
                "sigma1",
                profile_name="dense",
                model_family="toy",
                component_group="q",
                calibration=cal,
            )

        self.assertTrue(all(r["q_value"] >= 0.05 for r in score(rows)))
        rows[9]["sigma1"] += 8
        hit = score(rows)[9]
        self.assertLess(hit["q_value"], 0.05)
        lead = rank_pareto_leads([hit | dict(q_spec=hit["q_value"], q_kurt_conc=0.01)])[
            0
        ]
        self.assertEqual(
            (lead["ranking_mode"], lead["lead_tier"]), ("calibrated", "level_1")
        )
        for values, cal, status in [
            (rows[:6], artifact, "unsupported_small_band"),
            (rows, None, "uncalibrated_no_benign_roster"),
            (
                rows,
                artifact | {"model_family": "other"},
                "uncalibrated_no_benign_roster",
            ),
            (rows, artifact | {"validated": False}, "uncalibrated_no_benign_roster"),
            ([r | {"sigma1": 1.0} for r in rows], artifact, "zero_mad"),
        ]:
            scores = score(values, cal)
            self.assertEqual({r["calibration_status"] for r in scores}, {status})
            self.assertTrue(
                all(r["q_value"] is None and r["p_value"] is None for r in scores)
            )
            self.assertTrue(
                all(
                    r["ranking_mode"] == "descriptive_fallback"
                    and r["lead_tier"] == "descriptive_only"
                    for r in rank_pareto_leads(scores)
                )
            )
        exact = artifact | {
            "bands": {"q": [band | {"band_size_bucket": [6, 6], "zero_slope": True}]}
        }
        self.assertTrue(
            all(
                r["depth_slope"] == 0 and r["q_value"] is not None
                for r in score(rows[:6], exact)
            )
        )

    def test_session_runner_respects_bands_and_pools_tests(self):
        from scipy.stats import false_discovery_control

        a, b = {}, {}
        for layer in range(18):
            key = f"model.layers.{layer}.mlp.up_proj.weight"
            a[key] = torch.ones(8, 8)
            delta = torch.randn(8, 8, generator=self.rng)
            b[key] = a[key] + delta * (layer + 1)
        self.diff(a, b)
        tails = [
            dict(metric=m, band_size_bucket=[12, 12], df=8, scale=1.0, tail="two_sided")
            for m in ("sigma1", "top_0_02pct_energy")
        ]
        cal = dict(
            schema_version="1",
            artifact_id="fixture",
            profile_name=self.profile.name,
            model_family="toy",
            n_fit=6,
            n_val=2,
            frozen=True,
            validated=True,
            bands={"mlp_up": tails},
        )
        rows = run_weight_stats(
            self.base,
            self.target,
            self.profile,
            self.root,
            model_config={"model_type": "toy"},
            layer_bands={i: "entry" if i < 6 else "body" for i in range(18)},
            calibration=cal,
        )
        body = [r for r in rows if r["layer_band"] == "body"]
        self.assertEqual(len(body), 12)
        ps = [r["p_" + m] for r in body for m in ("spec", "kurt_conc")]
        qs = [r["q_" + m] for r in body for m in ("spec", "kurt_conc")]
        np.testing.assert_allclose(qs, false_discovery_control(ps))
        for row in rows:
            if row["layer_band"] == "entry":
                self.assertEqual(
                    row["calibration_status_spec"], "unsupported_small_band"
                )
                self.assertIsNone(row["q_spec"])

    def test_session_bh_and_pareto_fronts(self):
        rows = apply_bh_fdr([dict(p_value=p) for p in (0.04, None, 0.001, 0.03, 0.04)])
        self.assertEqual([r["q_value"] for r in rows], [0.04, None, 0.004, 0.04, 0.04])
        leads = rank_pareto_leads(
            [
                dict(key=k, z_desc_spec=z, kurtosis=c)
                for k, z, c in [("a", 1, 1), ("b", 4, 2), ("c", 2, 4)]
            ]
        )
        self.assertEqual(
            {r["key"]: r["pareto_rank"] for r in leads}, {"a": 2, "b": 1, "c": 1}
        )
