import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from explorer.forensics.diff_engine import stream_tensor_diff
from explorer.forensics.profile import default_profile_registry
from explorer.forensics.profiles.inkling2_contract import Inkling2ModelingContract
from explorer.forensics.profiles.inkling2_loop import (
    Inkling2LoopProfile,
    summarize_per_family_ulp,
)
from explorer.forensics.profiles.moe_router import analyze_static_router_layer


class MoEStaticTests(unittest.TestCase):
    def test_registry_discovery_and_taxonomy(self):
        reg = default_profile_registry()
        self.assertEqual([p.priority for p in reg.list_profiles()], [100, 50, 10])
        for model in (
            "mixtral",
            "qwen2_moe",
            "qwen3_moe",
            "deepseek_v2",
            "deepseek_v3",
        ):
            self.assertEqual(
                reg.resolve({"model_type": model}, []).name, "moe_standard"
            )
        key = "model.layers.31.experts.w2_weight"
        self.assertEqual(reg.resolve({}, [key]).name, "moe_standard")
        prof = reg.resolve({"num_experts": 4}, [key, "model.attn_res.foo_queries"])
        self.assertEqual(prof.name, "inkling2_loop")
        for name, group in {
            **{
                f"attn.{p}.weight": f"attn_{p}"
                for p in ("wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn")
            },
            "sconv.weight": "sconv",
            "attn.sink": "sink",
            "attn_res.attn_queries": "attn_res",
            "experts.w13_weight": "moe_expert",
            "experts.5.w2.weight": "moe_expert",
            "experts.w2_weight_outer_scale_denominator": "moe_expert_scale",
            "mlp.gate.weight": "moe_router",
            "mlp.gate.bias": "moe_router_bias",
            "mlp.gate.e_score_correction_bias": "moe_router_correction_bias",
            "vision.attn.wq_du.weight": "vision",
            "mtp.attn.wq_du.weight": "mtp",
            **{
                f"controllers.{branch}.{role}_weight": f"controller_{role}"
                for branch in ("attn", "k", "mlp", "v")
                for role in ("down", "gain", "forget")
            },
        }.items():
            meta = prof.classify_tensor("model.layers.31." + name, (3, 2, 4), "BF16")
            self.assertEqual(meta.component_group, group, name)
            self.assertEqual(meta.physical_layer, 31)
            self.assertEqual(prof.residual_lens_side(meta), "none")
        self.assertIsNone(prof.slice_audit_spec("experts.3.w2.weight", (4, 3, 2)))
        self.assertEqual(prof.slice_audit_spec("experts.w2_scale", (7, 3, 2)).count, 7)
        self.assertEqual(
            prof.unembed_key({}, {"model.embed.weight", "unembed.weight"}),
            "unembed.weight",
        )
        self.assertEqual(
            prof.unembed_key({"tie_word_embeddings": True}, {"embed"}), "embed"
        )
        with self.assertRaises(KeyError):
            prof.unembed_key({"tie_word_embeddings": 1}, {"embed"})
        with self.assertRaisesRegex(NotImplementedError, "M2"):
            prof.load_model(None)

    def test_verified_contract(self):
        contract = SimpleNamespace(
            rmsnorm_formula=dict(verified_from_source=True, formula="zero_centered"),
            residual_lens_whitelist={
                "wq_du": dict(side="input", verified_from_source=True),
                "router": dict(side="input", verified_from_source=False),
            },
        )
        contract.lens_side = lambda key: Inkling2ModelingContract.lens_side(
            contract, key
        )
        profile = Inkling2LoopProfile(contract)
        self.assertEqual(
            profile.residual_lens_side(
                profile.classify_tensor("attn.wq_du", (3, 4), "")
            ),
            "input",
        )
        self.assertEqual(
            profile.residual_lens_side(
                profile.classify_tensor("mlp.gate.weight", (3, 4), "")
            ),
            "none",
        )
        self.assertEqual(profile.rmsnorm_gain("", torch.tensor(0.5), {}).item(), 1.5)
        with self.assertRaises(ValueError):
            Inkling2LoopProfile().rmsnorm_gain("", torch.tensor(0.5), {})

    def test_core_slice_and_family_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, target, out = [Path(tmp) / s for s in ("base", "target", "out")]
            for path in (base, target, out / "static"):
                path.mkdir(parents=True)
            key = "layers.7.experts.w13_weight"
            initial = {key: torch.ones(3, 2, 5, dtype=torch.bfloat16)}
            for suffix in (
                "mlp.gate.weight",
                "mlp.gate.bias",
                "attn.wq_du",
                "controllers.v.down_weight",
                "controllers.v.gain_weight",
                "controllers.v.forget_weight",
            ):
                initial["layers.7." + suffix] = torch.ones(4, dtype=torch.bfloat16)
            save_file(initial, base / "model.safetensors")
            initial[key][1, 0, 0] = 2.0
            for k in list(initial)[1:]:
                initial[k][0] = 1 + 1 / 128
            save_file(initial, target / "model.safetensors")
            result = stream_tensor_diff(base, target, Inkling2LoopProfile(), out)
            rows, slices = result["tensor_rows"], result["slice_rows"]
            self.assertEqual([s["untouched"] for s in slices], [True, False, True])
            report = summarize_per_family_ulp(rows)
            for group in (
                "moe_router",
                "moe_router_bias",
                "attn_wq_du",
                "controller_down",
                "controller_gain",
                "controller_forget",
            ):
                self.assertEqual(report[group]["bit_steps_max"], 1)
                self.assertEqual(report[group]["exact_zero_rounding_frac"], 0.75)
                self.assertAlmostEqual(
                    report[group]["tensors"][0]["delta_over_rms_ulp_p99"], 0.97
                )

    def test_bias_only_affine_geometry(self):
        k = "layers.35.mlp.gate."
        base = {k + "weight": torch.eye(3, 4)}
        target = dict(
            base,
            **{
                k + "bias": torch.tensor([1.0, -1.0, 0.0]),
                k + "e_score_correction_bias": torch.tensor([2.0, 0.0, 0.0]),
            },
        )
        h = torch.tensor([1.0, 2.0, 3.0, 4.0])
        r = analyze_static_router_layer(base, target, 35, h, softcap=2.0)
        self.assertEqual(r["singular_values"].sum(), 0)
        self.assertEqual(r["boundary_shift"].sum(), 0)
        self.assertEqual(r["affine_margin_shift"][0, 1], 4.0)
        self.assertEqual(r["bias_margin_shift"][0, 1], 2.0)
        self.assertAlmostEqual(r["bias_shift_norm"].item(), 10**0.5)
        self.assertTrue(r["favored"][0] and r["suppressed"][1])
        self.assertNotEqual(r["nonlinear_margin_shift"][0, 1], 4.0)
        target[k + "weight"] = base[k + "weight"] * 2
        r = analyze_static_router_layer(base, target, 35, h)
        self.assertEqual(r["affine_margin_shift"][0, 1], 3.0)
        torch.testing.assert_close(
            (r["U"] * r["singular_values"]) @ r["V"].T, base[k + "weight"].double()
        )

    def test_sibling_bands_and_bh(self):
        rows = [
            dict(physical_layer=i, component_group="moe_router", score=(i * 13) % 7)
            for i in range(24)
        ]
        rows[11]["score"] = 1000.0
        profile = Inkling2LoopProfile()
        self.assertTrue(
            all(
                r["q_value"] is None
                for r in profile.score_siblings(rows, "score", "Derisked")
            )
        )
        artifact = dict(
            schema_version="1",
            artifact_id="test",
            profile_name=profile.name,
            model_family="Derisked",
            validated=True,
            frozen=True,
            n_fit=6,
            n_val=2,
            bands={
                "moe_router": [
                    dict(
                        band_size_bucket=[10, 20],
                        metric="score",
                        zero_slope=True,
                        df=8,
                        scale=1.0,
                        tail="upper",
                    )
                ]
            },
        )
        scored = profile.score_siblings(rows, "score", "Derisked", artifact)
        self.assertLess(
            next(r for r in scored if r["physical_layer"] == 11)["q_value"], 0.05
        )
        self.assertTrue(
            all(r["q_value"] is None for r in scored if r["band_size"] == 6)
        )
