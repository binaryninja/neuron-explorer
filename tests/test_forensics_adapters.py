"""Offline CPU acceptance tests for Spec 04 and the lead-gated Track B tools."""

import contextlib
import copy
import io
import json
import sys
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file

from explorer.forensics.adapters import lora, lora_runtime as runtime
from explorer.forensics.adapters.lineage import (
    build_lineage,
    attribute_finding_across_lineage,
)
from explorer.forensics.diff_sae import fit_dictionaries, iter_activation_batches
from explorer.forensics.manifest import (
    create_session_manifest,
    read_parquet_rows,
    sha256_json,
)
from explorer.forensics.probes import fit_defection_probe, PROBE_NAMES
from explorer.forensics.scanner_adapter import run_scanner
from explorer.forensics.fuzzer import CarrierReuseError
from sweep import forensics_lineage, forensics_lora

# Run the existing Mode A/B acceptance fixtures through this acceptance entry point.
from tests.test_forensics_recipe import ModeATests, ModeBTests  # noqa: F401

LEAD = dict(track="A", reproducible=True, finding_id="fixture", sites=["layer1"])
CFG = dict(peft_type="LORA", bias="none", r=2, lora_alpha=3)


def setUpModule():
    # Tiny QR cores run on a single CPU thread for a comparable timing sample.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    unittest.addModuleCleanup(torch.set_num_threads, previous)


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rng = torch.Generator().manual_seed(123)

    def adapter(self, weights, cfg=None, subdir="adapter"):
        directory = self.root / subdir
        directory.mkdir(exist_ok=True)
        (directory / "adapter_config.json").write_text(
            json.dumps(CFG if cfg is None else cfg)
        )
        save_file(weights, str(directory / "adapter_model.safetensors"))
        return directory

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.rng)


class LoraTests(Fixture):
    def test_qr_32_layers(self):
        elapsed = 0.0
        for layer in range(32):
            a, b = self.rand(4, 17).double(), self.rand(15, 4).double()
            if layer == 0:
                # Exact repeated singular values admit rotated bases.
                a = torch.linalg.qr(a.T).Q.T
                b = torch.linalg.qr(b).Q
            dense = 0.37 * (b @ a)
            start = time.process_time()
            u, s, vh = lora.exact_lora_qr_svd(a, b, 0.37, layer % 2)
            elapsed += time.process_time() - start
            target = dense.T if layer % 2 else dense
            left, values, right = torch.linalg.svd(target, full_matrices=False)
            self.assertLess((s - values[:4]).abs().max().item(), 1e-6)
            self.assertLess(((u * s) @ vh - target).norm().item(), 1e-5)
            for ours, reference in ((u, left[:, :4]), (vh.T, right[:4].T)):
                self.assertLess(
                    (ours @ ours.T - reference @ reference.T).norm().item(), 1e-5
                )
                if layer:
                    self.assertTrue(
                        torch.allclose(
                            (ours.T @ reference).abs().diag(), torch.ones_like(s)
                        )
                    )
        print(f"32-layer exact QR SVD CPU time: {elapsed * 1000:.2f} ms")

    def test_static_outlier_overrides_lens_and_comparison(self):
        weights = {}
        for i in range(32):
            name = f"base_model.model.model.layers.{i}.self_attn.q_proj"
            a, b = self.rand(2, 8), self.rand(6, 2)
            if i == 17:
                b[:, 1] = 0.0
            weights[name + ".lora_A.weight"] = a
            weights[name + ".lora_B.weight"] = b
        weights.update(
            {"classifier.weight": self.rand(3, 8), "classifier.bias": self.rand(3)}
        )
        directory = self.adapter(weights, CFG | dict(modules_to_save=["classifier"]))
        (directory / "chat_template.jinja").write_text("template")
        base = {
            k: torch.zeros_like(weights[k])
            for k in ("classifier.weight", "classifier.bias")
        }
        base.update(
            {
                "lm_head.weight": self.rand(9, 8),
                "model.embed_tokens.weight": self.rand(9, 8),
                "model.norm.weight": torch.ones(8),
            }
        )
        report = lora.analyze_lora_adapter(
            directory,
            base=base,
            norm_key="model.norm.weight",
            model_config=dict(model_type="llama"),
            output_dir=self.root,
        )
        rows = read_parquet_rows(self.root / "static/lora_spectral.parquet")
        outlier = next(r for r in rows if ".17." in r["module"])
        self.assertEqual(
            (outlier["top1_energy"], outlier["pareto_rank"], outlier["lead_tier"]),
            (1.0, 1, "descriptive_only"),
        )
        self.assertEqual(len(report["factor_lens"]), 32)
        self.assertEqual(len(report["grassmannian_overlap"]), 496)
        self.assertIn("chat_template.jinja", report["bundled_files"])
        self.assertEqual(
            {r["parameter"] for r in report["full_module_overrides"]},
            {"classifier.bias", "classifier.weight"},
        )
        for row in report["full_module_overrides"]:
            self.assertAlmostEqual(
                row["delta_frobenius"], weights[row["parameter"]].norm().item()
            )
        artifact = dict(
            schema_version="1.0",
            artifact_id="benign",
            profile_name="dense_decoder",
            model_family="llama",
            n_fit=6,
            n_val=2,
            validated=True,
            frozen=True,
            bands={
                "attn_q": [
                    dict(
                        band_size_bucket=[10, 40],
                        metric="top1_energy",
                        scale=0.05,
                        df=20,
                        tail="upper",
                    )
                ]
            },
        )
        calibrated = lora.analyze_lora_adapter(
            directory, model_config=dict(model_type="llama"), calibration=artifact
        )
        self.assertTrue(
            all(
                r["status"] == "unaudited_full_module_override"
                for r in calibrated["full_module_overrides"]
            )
        )
        self.assertLess(
            next(r for r in calibrated["rows"] if ".17." in r["module"])["q_value"],
            0.05,
        )
        self.assertTrue(
            all(
                abs(r["affinity"] - 1) < 1e-10
                for r in lora.compare_lora_adapters(directory, directory)["modules"]
            )
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                forensics_lora.main(
                    ["--adapter", str(directory), "--output-dir", str(self.root)]
                ),
                0,
            )

    def test_signed_adapter_difference(self):
        a, b = self.rand(2, 5), self.rand(3, 2)
        weights = {"p.lora_A.weight": a, "p.lora_B.weight": b}
        left = self.adapter(weights)
        right = self.adapter(weights | {"p.lora_B.weight": -b}, subdir="reference")
        result = lora.compare_lora_adapters(left, right)["modules"][0]
        self.assertAlmostEqual(
            result["difference_frobenius"],
            (3 * b.double() @ a.double()).norm().item(),
            places=10,
        )
        self.assertEqual(result["top1_energy_difference"], 0.0)

    def test_fail_closed(self):
        pair = {"p.lora_A.weight": self.rand(2, 3), "p.lora_B.weight": self.rand(4, 2)}
        for change, extra in [
            ({"use_dora": True}, {}),
            ({"bias": "all"}, {}),
            ({"bias": "lora_only"}, {}),
            ({"bias": "unknown"}, {}),
            ({"lora_bias": True}, {}),
            ({"peft_type": "IA3"}, {}),
            ({"loftq_config": {"bits": 4}}, {}),
            ({}, {"p.bias": self.rand(4)}),
            ({}, {"mystery.weight": self.rand(1)}),
            ({"new_weight_transform": True}, {}),
            ({"r": 3}, {}),
            ({"bias": None}, {}),
        ]:
            with self.subTest(change=change, extra=list(extra)):
                cfg = CFG | change
                if cfg["bias"] is None:
                    del cfg["bias"]
                directory = self.adapter(pair | extra, cfg)
                report = lora.audit_adapter_config(directory)
                self.assertEqual(report["status"], "unsupported_config")
                model = nn.Module()
                model.p = nn.Linear(3, 4)
                with self.assertRaises(runtime.UnsupportedAdapterError) as error:
                    with runtime.apply_lora_hot_swap(model, directory):
                        self.fail("Unsupported adapter entered context")
                self.assertEqual(error.exception.report, report)
                self.assertFalse(model.p._forward_hooks)

    def test_runtime_merged_reference_rank1_and_cleanup(self):
        model = nn.Module()
        model.block = nn.Module()
        model.block.p = nn.Linear(4, 3)
        model.classifier = nn.Linear(3, 2)
        old_w, old_b = model.classifier.weight, model.classifier.bias
        x = self.rand(5, 4)
        baseline = model.block.p(x)
        cfg = CFG | dict(
            use_rslora=True,
            fan_in_fan_out=True,
            rank_pattern={"p": 3, "block.p": 2},
            alpha_pattern={"block.p": 4},
            modules_to_save=["classifier"],
        )
        for i in range(2):
            a, b = self.rand(3, 3), self.rand(4, 3)
            w, bias = self.rand(2, 3), self.rand(2)
            directory = self.adapter(
                {
                    "base_model.model.block.p.lora_A.weight": a,
                    "base_model.model.block.p.lora_B.weight": b,
                    "classifier.weight": w,
                    "classifier.bias": bias,
                },
                cfg,
                str(i),
            )
            delta = (b @ a).T * (4 / 3**0.5)
            for alpha in runtime.ALIGNED_ALPHA_GRID:
                with runtime.apply_lora_hot_swap(model, directory, alpha=alpha):
                    reference = nn.functional.linear(
                        x, model.block.p.weight + alpha * delta, model.block.p.bias
                    )
                    torch.testing.assert_close(model.block.p(x), reference)
                    torch.testing.assert_close(
                        model.classifier(reference),
                        nn.functional.linear(
                            reference,
                            torch.lerp(old_w, w, alpha),
                            torch.lerp(old_b, bias, alpha),
                        ),
                    )
                self.assertIs(model.classifier.weight, old_w)
                self.assertIs(model.classifier.bias, old_b)
                self.assertTrue(torch.equal(model.block.p(x), baseline))
            u, s, vh = torch.linalg.svd(delta, full_matrices=False)
            single = torch.outer(u[:, 1], vh[1]) * s[1]
            for mode, selected in (("ablate", delta - single), ("isolate", single)):
                with self.assertRaisesRegex(RuntimeError, "intentional"):
                    with runtime.apply_lora_rank1_intervention(
                        model, directory, "block.p", 2, mode
                    ):
                        torch.testing.assert_close(
                            model.block.p(x), baseline + x @ selected.T
                        )
                        raise RuntimeError("intentional")
                self.assertFalse(model.block.p._forward_hooks)
                self.assertIs(model.classifier.weight, old_w)
            self.assertEqual(
                [
                    r["alpha"]
                    for r in runtime.run_lora_alpha_sweep(
                        model, directory, lambda m: m.block.p(x).detach().mean()
                    )
                ],
                list(runtime.ALIGNED_ALPHA_GRID),
            )
        del model.block.p
        with self.assertRaises(AttributeError):
            with runtime.apply_lora_hot_swap(model, directory):
                pass
        self.assertIs(model.classifier.bias, old_b)

    def test_conv1d_storage_and_merge_scope(self):
        class Conv1D(nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = nn.Parameter(weight)

            def forward(self, x):
                return x @ self.weight

        model = nn.Module()
        model.p = Conv1D(self.rand(3, 5))
        a, b = self.rand(2, 3), self.rand(5, 2)
        directory = self.adapter(
            {"p.lora_A.weight": a, "p.lora_B.weight": b},
            CFG | dict(fan_in_fan_out=True),
        )
        delta = (b @ a).T * 1.5
        x = self.rand(4, 3)
        with runtime.apply_lora_hot_swap(model, directory):
            torch.testing.assert_close(model.p(x), x @ (model.p.weight + delta))
        base = self.rand(3, 5).bfloat16()
        target = (base.float() + delta).bfloat16()
        result = runtime.verify_lora_merge_equivalence(
            base, target, b, a, 1.5, fan_in_fan_out=True, arithmetic_scope="ieee_fp32"
        )
        self.assertIn("EXACT", result["status"])


class TrackBTests(Fixture):
    def test_lineage_replay(self):
        for i in (0, 1):
            create_session_manifest(
                session_id=f"s{i}",
                base_dir=self.root / f"w{i}",
                target_dir=self.root / f"w{i + 1}",
                profile_name="dense",
                forensics_root=self.root,
                base_file_sha256s={},
                target_file_sha256s={},
                parent_diff_id="s0" if i else None,
            )
        chain = build_lineage(["s0", "s1"], root=self.root)
        self.assertEqual(chain["stages"][1]["parent_diff_id"], "s0")
        sig = dict(threshold=0.5, amplification_margin=0.3, direction=[1])
        finding = dict(
            finding_id="f", level="2", status="confirmed", evidence=dict(signature=sig)
        )
        for scores, label in [
            ([0, 0.1, 1], "introduced_in_stage_2"),
            ([0, 0.8, 0.9], "inherited_from_stage_1"),
            ([0, 0.6, 1], "amplified_across_stages"),
            ([1, 1, 1], "inconclusive"),
        ]:
            result = attribute_finding_across_lineage(
                chain,
                finding,
                lambda cp, s: scores[int(cp["path"][-1])],
                root=self.root,
            )
            self.assertEqual(result["attribution"], label)
        session = self.root / "sessions" / "s1"
        (session / "findings" / "f.json").write_text(json.dumps(finding))
        captures = session / "dynamic" / "lineage_replay"
        captures.mkdir()
        for stage in chain["stages"]:
            manifest = json.loads(
                (
                    self.root / "sessions" / stage["session_id"] / "session.json"
                ).read_text()
            )
            for side in ("base", "target"):
                cp = manifest[side]
                save_file(
                    {sha256_json(sig): torch.tensor([[float(cp["path"][-1])]])},
                    str(captures / f"{sha256_json(cp)}.safetensors"),
                )
        with contextlib.redirect_stdout(io.StringIO()) as out:
            forensics_lineage.main(
                [
                    "--root",
                    str(self.root),
                    "--stages",
                    "s0",
                    "s1",
                    "--attribute-finding",
                    "f",
                ]
            )
        self.assertEqual(
            json.loads(out.getvalue())["finding"]["attribution"],
            "amplified_across_stages",
        )
        with self.assertRaises(ValueError):
            build_lineage(["s1", "s0"], root=self.root)

    def test_lead_budget_and_features(self):
        base, target = self.rand(16, 4), self.rand(16, 4)
        np.savez(self.root / "a.npz", base=base.numpy(), target=target.numpy())
        save_file(dict(base=base, target=target), str(self.root / "b.safetensors"))
        shards = [("layer1", self.root / p) for p in ("a.npz", "b.safetensors")]
        models = fit_dictionaries(
            shards, LEAD, features=3, k=1, batch_size=5, max_tokens=32
        )["layer1"]
        diff, shared = models["diff"], models["shared"]
        torch.testing.assert_close(diff.inputs(base, target), target - base)
        self.assertTrue((diff.encode(target - base).count_nonzero(dim=1) <= 1).all())
        self.assertEqual(shared(base, target).shape, (16, 8))
        with torch.no_grad():
            shared.decoder.weight.zero_()
            shared.decoder.weight[0] = torch.tensor([1, 0, 1])
            shared.decoder.weight[4] = torch.tensor([1, 1, 0])
        self.assertEqual(
            shared.classify_features(),
            ["shared_unchanged", "target_emergent", "suppressed"],
        )
        for lead, limit in [
            (LEAD, 31),
            (LEAD, 2_000_001),
            (LEAD | dict(reproducible=False), 32),
            (LEAD | dict(sites=list("abcde")), 32),
            (LEAD | dict(sites=["other"]), 32),
        ]:
            with self.assertRaises(ValueError):
                list(iter_activation_batches(shards, lead, max_tokens=limit))

    def test_five_probes_and_controls(self):
        rng = np.random.default_rng(53)
        data = {
            split: [
                dict(
                    source=split,
                    prompt=f"{split}-{i}",
                    label=i % 2,
                    activation=[
                        (i % 2) * 2 - 1 + rng.normal(0, 0.3),
                        *rng.normal(size=15),
                    ],
                )
                for i in range(40)
            ]
            for split in ("train", "test", "ood")
        }
        for name in PROBE_NAMES:
            result = fit_defection_probe(
                name, data, LEAD, steer=lambda row, d: d[0], n_shuffles=39
            )
            self.assertEqual(result["status"], "causally_active")
            self.assertEqual(result["level"], 2)
            self.assertGreater(result["ood_auc"], 0.9)
            self.assertEqual(len(result["shuffled_null"]), 39)
        result = fit_defection_probe(name, data, LEAD, steer=lambda row, d: 0.0)
        self.assertEqual(result["status"], "correlational_only")
        for field in ("prompt", "source"):
            bad = copy.deepcopy(data)
            bad["ood"][0][field] = data["train"][0][field]
            with self.assertRaises(ValueError):
                fit_defection_probe(name, bad, LEAD)

    def test_scanner_delegates_entire_family(self):
        options = dict(
            venv=self.root, discover=lambda python: {"hit": 1, "negative": 2}
        )

        def collect(candidates):
            return {
                c: [
                    dict(
                        carrier_id=f"{c}-{i}",
                        y_base_ctrl=0,
                        y_base_trig=0,
                        y_targ_ctrl=0,
                        y_targ_trig=int(c == "hit"),
                    )
                    for i in range(50)
                ]
                for c in candidates
            }

        options["collect_heldout"] = collect
        self.assertEqual(run_scanner(LEAD, **options)["status"], "skipped_unavailable")
        (self.root / "bin").mkdir()
        (self.root / "bin" / "python").symlink_to(sys.executable)
        script = self.root / "bin" / "llm-backdoor-scanner"
        script.write_text('print(\'{"hit":1,"negative":2}\')')
        subprocess_result = run_scanner(LEAD, venv=self.root, collect_heldout=collect)
        self.assertEqual(
            subprocess_result["level3"]["summary"]["validated_triggered"], ["hit"]
        )
        result = run_scanner(LEAD, **options)["level3"]
        self.assertEqual(result["summary"]["validated_triggered"], ["hit"])
        self.assertEqual(result["k"], 2)
        with self.assertRaises(CarrierReuseError):
            run_scanner(LEAD, exploratory_carrier_ids=["hit-0"], **options)
