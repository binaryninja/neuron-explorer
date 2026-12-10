"""Non-GPU unit tests for Dense #7 (effective_weight_transform, neuron diff, connection cones)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from explorer.forensics.manifest import read_parquet_rows
from explorer.forensics.profiles.dense import DenseProfile
from explorer.forensics.profiles.dense_neurons import (
    compute_differential_connection_cones,
    profile_mlp_layer_neurons,
    write_dense_neuron_artifacts,
)
from safetensors.torch import save_file as save_safetensors
from sweep.forensics_static import run_static_forensics


class DenseProfileGeometryTests(unittest.TestCase):
    def test_effective_weight_transform_invariants_and_qwen35_gate_split(self) -> None:
        torch.manual_seed(0)
        prof = DenseProfile()
        cfg = {"model_type": "qwen3_5", "num_attention_heads": 2}
        h, dh, d_model = 2, 4, 8
        # Packed Qwen3.5 q_proj: [H * 2 * dh, d_model]
        w_base = torch.randn(h * 2 * dh, d_model, dtype=torch.float32)
        q_norm_base = torch.randn(dh, dtype=torch.float32) * 0.1
        norms = {"q_norm": (q_norm_base, q_norm_base.clone())}
        key = "model.layers.0.self_attn.q_proj.weight"

        # (a) Positive whole-head rescaling on head 0 -> effective delta ~= 0
        w_rescaled = w_base.clone().view(h, 2 * dh, d_model)
        w_rescaled[0, :dh, :] *= 3.5
        res_a = prof.effective_weight_transform(
            key, w_base, w_rescaled.reshape_as(w_base), norms, cfg
        )
        self.assertIsNotNone(res_a)
        assert res_a is not None
        self.assertTrue(res_a.notes["packed_q_gate"])
        self.assertLess(float(res_a.effective_delta.norm().item()), 1e-5)
        self.assertLess(float(res_a.extra_raw_deltas["attn_q_gate"].norm().item()), 1e-6)

        # (b) Single-row rescaling inside head 0 -> edit preserved (> 0)
        w_row = w_base.clone().view(h, 2 * dh, d_model)
        w_row[0, 0, :] *= 2.0
        res_b = prof.effective_weight_transform(
            key, w_base, w_row.reshape_as(w_base), norms, cfg
        )
        assert res_b is not None
        self.assertGreater(float(res_b.effective_delta.norm().item()), 0.1)

        # (c) Gate-only edit -> fully preserved in extra_raw_deltas["attn_q_gate"]
        w_gate = w_base.clone().view(h, 2 * dh, d_model)
        w_gate[1, dh:, :] += 0.5
        res_c = prof.effective_weight_transform(
            key, w_base, w_gate.reshape_as(w_base), norms, cfg
        )
        assert res_c is not None
        self.assertLess(float(res_c.effective_delta.norm().item()), 1e-5)
        self.assertGreater(float(res_c.extra_raw_deltas["attn_q_gate"].norm().item()), 1.0)

        # (d) Head sign flip or q_norm edit -> preserved (> 0)
        w_flip = w_base.clone().view(h, 2 * dh, d_model)
        w_flip[0, :dh, :] *= -1.0
        res_d1 = prof.effective_weight_transform(
            key, w_base, w_flip.reshape_as(w_base), norms, cfg
        )
        assert res_d1 is not None
        self.assertGreater(float(res_d1.effective_delta.norm().item()), 1.0)

        res_d2 = prof.effective_weight_transform(
            key,
            w_base,
            w_base.clone(),
            {"q_norm": (q_norm_base, q_norm_base + 0.5)},
            cfg,
        )
        assert res_d2 is not None
        self.assertGreater(float(res_d2.effective_delta.norm().item()), 0.5)

    def test_mlp_neuron_diff_catches_1_neuron_and_sparse_zero_mad_without_blowup(self) -> None:
        torch.manual_seed(1)
        prof = DenseProfile()
        cfg = {"model_type": "qwen3_5"}
        d_inter, d_model, vocab = 64, 16, 32

        gb = torch.randn(d_inter, d_model) * 0.1
        ub = torch.randn(d_inter, d_model) * 0.1
        db = torch.randn(d_model, d_inter) * 0.1
        unembed = torch.randn(vocab, d_model) * 0.2
        final_norm = torch.zeros(d_model)  # Qwen3.5 gain = 1 + 0 = 1

        # Case 1: 1-neuron sparse edit (98.4% zero-delta -> MAD == 0)
        gt = gb.clone()
        ut = ub.clone()
        dt = db.clone()
        gt[17] += 0.3
        ut[17] += 0.3
        dt[:, 17] += 0.3

        res1 = profile_mlp_layer_neurons(
            layer_idx=5,
            gate_base=gb,
            gate_target=gt,
            up_base=ub,
            up_target=ut,
            down_base=db,
            down_target=dt,
            profile=prof,
            model_config=cfg,
            unembed_weight=unembed,
            final_norm_base=final_norm,
            final_norm_target=final_norm,
        )
        self.assertTrue(res1["sparse_delta_regime"])
        self.assertEqual(res1["modified_count"], 1)
        top = res1["rows"][0]
        self.assertEqual(top["neuron_idx"], 17)
        self.assertAlmostEqual(top["energy_share"], 1.0, places=5)
        self.assertGreater(top["max_down_logit_shift"], 0.0)
        # All unmodified neurons must have exact 0.0 and no finite/huge MAD blowup
        for row in res1["rows"][1:]:
            self.assertFalse(row["modified"])
            self.assertEqual(row["primary_score"], 0.0)
            self.assertEqual(row["support_robust_z"], 0.0)
            self.assertTrue(math.isfinite(row["primary_score"]))

        # Case 2: >= 50% exact zero-delta edit (40/64 zero, 24 modified -> MAD == 0)
        gt2, ut2, dt2 = gb.clone(), ub.clone(), db.clone()
        gt2[:24] += 0.05
        ut2[:24] += 0.05
        dt2[:, :24] += 0.05
        gt2[3] += 0.4
        ut2[3] += 0.4
        dt2[:, 3] += 0.4

        res2 = profile_mlp_layer_neurons(
            layer_idx=6,
            gate_base=gb,
            gate_target=gt2,
            up_base=ub,
            up_target=ut2,
            down_base=db,
            down_target=dt2,
        )
        self.assertTrue(res2["sparse_delta_regime"])
        self.assertEqual(res2["rows"][0]["neuron_idx"], 3)
        for row in res2["rows"]:
            self.assertTrue(math.isfinite(row["primary_score"]))
            self.assertLess(abs(row["primary_score"]), 1e6)

    def test_differential_connection_cones_capture_norm_only_edits(self) -> None:
        prof = DenseProfile()
        cfg_qwen = {"model_type": "qwen3_5"}
        cfg_llama = {"model_type": "llama"}

        d_vec = torch.tensor([1.0, 2.0, -1.0, 0.5])
        r_vec = torch.tensor([0.5, 1.0, -0.5, 2.0])
        writers = [{"layer": 1, "neuron_idx": 4, "d_base": d_vec, "d_target": d_vec}]
        readers = [{"layer": 3, "neuron_idx": 9, "r_base": r_vec, "r_target": r_vec, "proj": "gate"}]

        # Norm-only edit on layer 3 post_attention_layernorm (weights untouched!)
        w_norm_b = torch.zeros(4)
        w_norm_t = torch.tensor([0.5, 0.0, 0.0, 0.0])

        edges_qwen = compute_differential_connection_cones(
            writers=writers,
            readers=readers,
            post_attn_norms={3: (w_norm_b, w_norm_t)},
            profile=prof,
            model_config=cfg_qwen,
        )
        self.assertEqual(len(edges_qwen), 1)
        # Qwen3.5 gain = 1 + w: c_base = dot(d, r) = 0.5 + 2 + 0.5 + 1 = 4.0
        # c_target adds 0.5 * d[0] * r[0] = 0.25 -> delta_c = 0.25
        self.assertAlmostEqual(edges_qwen[0]["c_base"], 4.0, places=5)
        self.assertAlmostEqual(edges_qwen[0]["delta_c"], 0.25, places=5)

        # Llama gain = w: c_base = 0.0, c_target = 0.25
        edges_llama = compute_differential_connection_cones(
            writers=writers,
            readers=readers,
            post_attn_norms={3: (w_norm_b, w_norm_t)},
            profile=prof,
            model_config=cfg_llama,
        )
        self.assertAlmostEqual(edges_llama[0]["c_base"], 0.0, places=5)
        self.assertAlmostEqual(edges_llama[0]["delta_c"], 0.25, places=5)

        with tempfile.TemporaryDirectory() as td:
            paths = write_dense_neuron_artifacts(td, [{"neuron_idx": 0}], edges_qwen)
            self.assertEqual(len(read_parquet_rows(paths["dense_cone_diff"])), 1)

    def test_end_to_end_static_forensics_cli_pipeline(self) -> None:
        import json

        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir, tdir, froot = root / "base", root / "target", root / "forensics"
            bdir.mkdir()
            tdir.mkdir()

            cfg = {
                "model_type": "qwen3_5",
                "hidden_size": 8,
                "num_attention_heads": 2,
                "head_dim": 4,
                "tie_word_embeddings": True,
            }
            (bdir / "config.json").write_text(
                json.dumps({**cfg, "transformers_version": "5.22.0"}), encoding="utf-8"
            )
            (tdir / "config.json").write_text(
                json.dumps({**cfg, "transformers_version": "5.24.0"}), encoding="utf-8"
            )

            base_tensors = {
                "model.embed_tokens.weight": torch.randn(16, 8, dtype=torch.bfloat16) * 0.1,
                "model.norm.weight": torch.zeros(8, dtype=torch.bfloat16),
            }
            for layer in (0, 1):
                base_tensors.update(
                    {
                        f"model.layers.{layer}.input_layernorm.weight": torch.zeros(8, dtype=torch.bfloat16),
                        f"model.layers.{layer}.post_attention_layernorm.weight": torch.zeros(8, dtype=torch.bfloat16),
                        f"model.layers.{layer}.self_attn.q_proj.weight": torch.randn(16, 8, dtype=torch.bfloat16) * 0.1,
                        f"model.layers.{layer}.self_attn.q_norm.weight": torch.zeros(4, dtype=torch.bfloat16),
                        f"model.layers.{layer}.mlp.gate_proj.weight": torch.randn(12, 8, dtype=torch.bfloat16) * 0.1,
                        f"model.layers.{layer}.mlp.up_proj.weight": torch.randn(12, 8, dtype=torch.bfloat16) * 0.1,
                        f"model.layers.{layer}.mlp.down_proj.weight": torch.randn(8, 12, dtype=torch.bfloat16) * 0.1,
                    }
                )
            target_tensors = {k: v.clone() for k, v in base_tensors.items()}
            # Inject 1-neuron MLP edit at layers 0 and 1 + gate-channel edit on layer 0 q_proj
            target_tensors["model.layers.0.mlp.gate_proj.weight"][2] += 0.5
            target_tensors["model.layers.0.mlp.up_proj.weight"][2] += 0.5
            target_tensors["model.layers.0.mlp.down_proj.weight"][:, 2] += 0.5
            target_tensors["model.layers.1.mlp.gate_proj.weight"][5] += 0.4
            target_tensors["model.layers.1.mlp.up_proj.weight"][5] += 0.4
            target_tensors["model.layers.1.mlp.down_proj.weight"][:, 5] += 0.4
            target_tensors["model.layers.0.self_attn.q_proj.weight"][4:8, :] += 0.3

            save_safetensors(base_tensors, str(bdir / "model.safetensors"))
            save_safetensors(target_tensors, str(tdir / "model.safetensors"))

            summary = run_static_forensics(
                session_id="e2e_qwen35",
                base_dir=bdir,
                target_dir=tdir,
                forensics_root=froot,
                device="cpu",
            )
            self.assertEqual(summary["profile_name"], "dense_decoder")
            self.assertEqual(summary["tensors_modified"], 7)
            self.assertEqual(summary["semantic_non_tensor_findings"], [])
            sdir = Path(summary["session_dir"])
            for rel in (
                "session.json",
                "integrity_cert.json",
                "static/non_tensor_diff.json",
                "static/tensor_diff.parquet",
                "static/weight_stats.parquet",
                "static/spectral_summary.parquet",
                "static/svd_factors.safetensors",
                "static/cross_layer_sim.npz",
                "static/dense_neuron_diff.parquet",
                "static/dense_cone_diff.parquet",
            ):
                self.assertTrue((sdir / rel).exists(), f"Missing artifact: {rel}")

            ws_rows = read_parquet_rows(sdir / "static/weight_stats.parquet")
            channels = {(r["key"], r["channel"]) for r in ws_rows}
            self.assertIn(("model.layers.0.self_attn.q_proj.weight", "effective"), channels)
            self.assertIn(("model.layers.0.self_attn.q_proj.weight", "attn_q_gate"), channels)
            cone_rows = read_parquet_rows(sdir / "static/dense_cone_diff.parquet")
            self.assertGreater(len(cone_rows), 0)


if __name__ == "__main__":
    unittest.main()
