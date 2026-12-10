"""CPU-only endpoint and full-vocabulary regression fixtures."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

from explorer.forensics.corpus_scan import (
    CorpusNotConfiguredError,
    CorpusWindow,
    can_reuse_target_head,
    compute_chunked_exact_kl,
    resolve_corpus_path,
    scan_corpus_path_a,
    scan_corpus_path_b,
)
from explorer.forensics.manifest import read_parquet_rows
from explorer.forensics.overlay import (
    UnhandledModifiedKeysError,
    acquire_gpu_lock,
    apply_overlay,
    measure_endpoint_rounding_gap,
    verify_overlay_equivalence,
    write_preflight_json,
)
from explorer.forensics.profile import DeltaSpec, LoadOptions, ModelHandle
from explorer.forensics.profiles.dense_dynamic import (
    apply_dense_continuous_overlay,
    apply_dense_folded_overlay,
    attach_dense_capture_hooks,
    build_logit_head_handle,
    dense_logical_sites,
    load_dense_logit_head,
    load_dense_model,
)


class Profile:
    apply_folded_overlay = staticmethod(apply_dense_folded_overlay)
    apply_continuous_overlay = staticmethod(apply_dense_continuous_overlay)


def handle(model, config=None, path="."):
    return ModelHandle(model, config or {}, Path(path), "dense_decoder", "cpu")


class Packed(nn.Module):
    algorithm = "FP8"

    def __init__(self, weight, scale):
        super().__init__()
        self.register_buffer("packed_weight", weight.to(torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.tensor(1.0))
        self.register_buffer("input_scale", torch.tensor(scale))
        self.register_buffer("weight_scale_2", None)
        self.prepare()

    @property
    def weight(self):
        raise AssertionError("Overlay must never use read-only weight")

    def prepare(self):
        self.ceiling = float(self.input_scale) * 448

    def forward(self, x):
        codes = (x.float() / self.input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        return F.linear(
            codes.float() * self.input_scale,
            self.packed_weight.float() * self.weight_scale,
        ).to(torch.bfloat16)


class OverlayTest(unittest.TestCase):
    def test_exact_greedy_counts_for_159_positions(self):
        model = nn.Linear(2, 2, bias=False)
        model.weight.data.copy_(torch.eye(2))
        target = deepcopy(model)
        inputs = torch.tensor([[1., 0.]] * 158 + [[0., 1.]])
        with TemporaryDirectory() as tmp:
            def verify():
                return verify_overlay_equivalence(
                    handle(model), handle(target), Profile(), {}, inputs, [], tmp, atol=2
                )

            report = verify()
            self.assertTrue(report["passed"])
            self.assertEqual(report["token_positions"], 159)
            self.assertEqual(report["greedy_token_mismatches"], 0)
            self.assertEqual(report["greedy_token_match_rate"], 1.0)
            target.weight.data[:, 1] = torch.tensor([1., 0.])
            with self.assertRaisesRegex(ValueError, "equivalence"):
                verify()
            report = json.loads((Path(tmp) / "dynamic/equivalence_check.json").read_text())
            self.assertEqual(report["greedy_token_mismatches"], 1)
            self.assertEqual(report["greedy_token_match_rate"], 158 / 159)

    def test_fp16_norm_equivalence(self):
        model = nn.Sequential(nn.LayerNorm(3), nn.Linear(3, 5)).half()
        target = deepcopy(model)
        with torch.no_grad():
            target[0].weight[0] = 1.0009765625
        delta = target[0].weight.detach().float() - model[0].weight.detach().float()
        edits = {"0.weight": DeltaSpec(delta / 2, 2)}
        with TemporaryDirectory() as tmp:
            with apply_overlay(handle(model), Profile(), edits, 1):
                self.assertEqual(model[0].weight.dtype, torch.float16)
                self.assertTrue(torch.equal(model[0].weight, target[0].weight))
            result = verify_overlay_equivalence(
                handle(model),
                handle(target),
                Profile(),
                edits,
                torch.tensor([[3, 1, -1]], dtype=torch.float16),
                [{"key": "0.weight", "status": "modified"}],
                tmp,
            )
            self.assertEqual(result["max_abs_logit_diff"], 0.0)
            self.assertTrue(
                json.loads((Path(tmp) / "dynamic/equivalence_check.json").read_text())[
                    "passed"
                ]
            )
        self.assertTrue(torch.all(model[0].weight == 1))

    def test_tied_coverage_gate_before_forward(self):
        model = nn.Module()
        model.embed = nn.Embedding(3, 2)
        model.head = nn.Linear(2, 3)
        model.head.weight = model.embed.weight
        base = model.embed.weight.detach().clone()
        edits = {
            k: DeltaSpec(torch.ones_like(base)) for k in ("embed.weight", "head.weight")
        }
        with apply_overlay(handle(model), Profile(), edits, 1.0) as overlay:
            self.assertEqual(overlay.tied_alias_keys, {"head.weight"})
            self.assertTrue(torch.equal(model.head.weight, base + 1))
        rows = [
            dict(key=k, status="modified")
            for k in (*edits, "head.bias", "visual.weight")
        ]
        with (
            TemporaryDirectory() as tmp,
            self.assertRaises(UnhandledModifiedKeysError) as ctx,
        ):
            verify_overlay_equivalence(
                handle(model),
                handle(model),
                Profile(),
                edits,
                None,
                rows,
                tmp,
                skipped_unloaded_keys=["visual.weight", "head.bias"],
            )
        self.assertEqual(
            ctx.exception.coverage["unhandled_modified_keys"], ["head.bias"]
        )
        self.assertEqual(
            ctx.exception.coverage["skipped_unloaded_keys"], ["visual.weight"]
        )
        self.assertTrue(torch.equal(model.head.weight, base))

    def test_packed_endpoints_sweep_and_restoration(self):
        model = nn.Sequential(Packed(torch.zeros(1, 1), 1.0))
        x = torch.tensor([[1.07]], dtype=torch.bfloat16)
        edits = {"0.weight": DeltaSpec(torch.ones(1, 1))}
        for scale, expected in [(1.0, 1.125), (1.5, 1.03125)]:
            target = Packed(torch.ones(1, 1), scale)
            buffers = {"0": dict(target.named_buffers())}
            self.assertEqual(target(x).item(), expected)
            for alpha in (0.0, 1.0, 0.5, 1.25, -1.0):
                with self.assertRaisesRegex(RuntimeError, "interrupt"):
                    with apply_overlay(
                        handle(model),
                        Profile(),
                        edits,
                        alpha,
                        packed_target_buffers=buffers,
                    ) as overlay:
                        swap = alpha in (0, 1)
                        self.assertEqual(
                            overlay.mode_actual,
                            "packed_buffer_swap"
                            if swap
                            else "packed_quantized_input_fp_hook",
                        )
                        self.assertEqual(
                            overlay.input_scale_differs, scale != 1 and not swap
                        )
                        self.assertEqual(
                            model(x).item(), alpha * (expected if swap else 1.125)
                        )
                        raise RuntimeError("interrupt")
                self.assertEqual(model(x).item(), 0)
                self.assertEqual(model[0].ceiling, 448)
            with apply_overlay(handle(model), Profile(), edits, 1) as overlay:
                self.assertEqual(overlay.mode_actual, "packed_quantized_input_fp_hook")
                self.assertEqual(model(x).item(), 1.125)

    def test_recipe_endpoint_rounding_gap(self):
        model = nn.Linear(1, 1, bias=False).bfloat16()
        model.weight.data.fill_(1)
        edits = {"weight": DeltaSpec(torch.tensor([[0.001]]), recipe_scale=1.35)}
        x = torch.ones(1, 1, dtype=torch.bfloat16)
        gap = measure_endpoint_rounding_gap(handle(model), Profile(), edits, x)
        self.assertAlmostEqual(gap["max_abs_logit_diff"], 0.00135, places=6)
        self.assertEqual(model(x).item(), 1)

    def test_lock_and_preflight(self):
        with TemporaryDirectory() as tmp:
            with acquire_gpu_lock(tmp), self.assertRaises(BlockingIOError):
                with acquire_gpu_lock(tmp):
                    pass
            with (
                acquire_gpu_lock(tmp),
                patch(
                    "explorer.forensics.manifest.read_mem_available_gib",
                    return_value=11,
                ),
            ):
                self.assertFalse(write_preflight_json(tmp)["mem_ok"])
                self.assertTrue((Path(tmp) / "dynamic/preflight.json").is_file())

    def test_missing_corpus(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            self.assertRaises(CorpusNotConfiguredError),
        ):
            resolve_corpus_path()


class ToyLM(nn.Module):
    def __init__(self, head, config):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.tensor([[1.07], [1.0]]))
        self.lm_head = head
        self.config_dict = config

    def hidden(self, ids):
        return self.embed(ids)

    def forward(self, ids):
        logits = self.lm_head(self.hidden(ids))
        cap = self.config_dict.get("final_logit_softcapping")
        return cap * (logits / cap).tanh() if cap else logits


def save_head(model, path):
    path.mkdir()
    state = {
        k.replace("packed_weight", "weight"): v
        for k, v in model.lm_head.state_dict().items()
    }
    save_file({"lm_head." + k: v for k, v in state.items()}, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(model.config_dict))


class ScanTest(unittest.TestCase):
    def exercise(self, fixture):
        config = {"final_logit_softcapping": 2.0} if fixture == "softcap" else {}
        w = torch.zeros(80, 1)
        w[:64] = 2
        w[64::2] = -2
        if fixture == "softcap":
            w[0] = 100
        if fixture == "packed":
            base = ToyLM(Packed(w, 1.0), config)
        else:
            base = ToyLM(nn.Linear(1, 80, bias=fixture == "bias"), config)
            base.lm_head.weight.data.copy_(w)
            if fixture == "bias":
                base.lm_head.bias.data.zero_()
        target = deepcopy(base)
        kwargs = {}
        if fixture == "packed":
            target.lm_head.input_scale.fill_(1.5)
            kwargs["packed_target_buffers"] = {
                "lm_head": dict(target.lm_head.named_buffers())
            }
            edits = {"lm_head.weight": DeltaSpec(torch.zeros_like(w))}
            modified = "lm_head.input_scale"
        elif fixture == "bias":
            target.lm_head.bias.data[4] = 7
            modified = "lm_head.bias"
            edits = {modified: DeltaSpec(target.lm_head.bias.detach().clone())}
        else:
            wt = target.lm_head.weight.data
            if fixture == "softcap":
                wt[0], wt[1] = 2, 100
            else:
                wt[64:] = wt[64:].roll(1, 0)
            modified = "lm_head.weight"
            edits = {modified: DeltaSpec(wt - w)}
        ids = torch.tensor([0, 1, 0])
        a, b = base(ids).float(), target(ids).float()
        p, q = a.double().log_softmax(-1), b.double().log_softmax(-1)
        reference = (p.exp() * (p - q)).sum(-1)
        self.assertGreater(reference.max(), 1e-5)
        if fixture == "tail":
            torch.testing.assert_close(p.topk(64).values, q.topk(64).values)
        if fixture == "softcap":
            raw_a = base.lm_head(base.hidden(ids)).log_softmax(-1)
            raw_b = target.lm_head(target.hidden(ids)).log_softmax(-1)
            self.assertGreater(
                ((raw_a.exp() * (raw_a - raw_b)).sum(-1) - reference).min(), 50
            )
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bp, tp = tmp / "base", tmp / "target"
            save_head(base, bp)
            save_head(target, tp)
            corpus = tmp / "corpus"
            corpus.write_text("0 1 0")
            base_h, target_h = handle(base, config, bp), handle(target, config, tp)
            base_head = load_dense_logit_head(bp, "cpu", LoadOptions())
            rows = [
                dict(key=k, status="modified" if k == modified else "byte_identical")
                for k in base_head.head_tensor_keys
            ]
            live = build_logit_head_handle(base, config, bp)
            target_head = build_logit_head_handle(target, config, tp)
            self.assertFalse(can_reuse_target_head(base_head, target_head, rows))
            opts = dict(
                iter_windows=lambda path: [
                    CorpusWindow(
                        "doc",
                        0,
                        torch.tensor([int(v) for v in path.read_text().split()]),
                    )
                ],
                corpus_path=corpus,
                capture_hidden=lambda h, ids: h.model.hidden(ids),
                chunk_size=2,
                session_dir=tmp,
            )
            profile = Profile()
            path_a = scan_corpus_path_a(
                base_h, profile, edits, base_head, live, **opts, **kwargs
            )
            profile.load_model = lambda path, *_: base_h if path == bp else target_h
            with patch.object(
                profile, "load_logit_head", create=True, wraps=load_dense_logit_head
            ) as loader:
                path_b = scan_corpus_path_b(
                    bp, tp, profile, "cpu", LoadOptions(), rows, **opts
                )
                loader.assert_called_once_with(bp, "cpu", LoadOptions())
            for actual in [
                path_a,
                path_b,
                read_parquet_rows(tmp / "dynamic/corpus_divergence.parquet"),
            ]:
                self.assertEqual([r["token_rank"] for r in actual], [1, 2, 3])
                for r in actual:
                    self.assertLess(
                        abs(r["kl"] - reference[r["token_position"]].item()), 1e-5
                    )
                    self.assertEqual(len(r["base_top_ids"]), 64)
            self.assertFalse(list((tmp / "dynamic").rglob("*.safetensors")))

    def test_local_gemma_capture_and_sequential_reuse(self):
        from transformers import Gemma2Config, Gemma2ForCausalLM

        config = Gemma2Config(
            vocab_size=80,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_key_value_heads=1,
            num_attention_heads=2,
            head_dim=8,
            final_logit_softcapping=1.0,
        )
        with torch.random.fork_rng(), TemporaryDirectory() as directory:
            torch.manual_seed(18)
            root = Path(directory)
            base, target = root / "base", root / "target"
            model = Gemma2ForCausalLM(config).eval()
            model.save_pretrained(base)
            ids = torch.tensor([5, 6, 1])
            with torch.no_grad():
                a = model(ids[None]).logits.double().log_softmax(-1)
                model.model.norm.weight.add_(1)
                b = model(ids[None]).logits.double().log_softmax(-1)
            model.save_pretrained(target)
            reference = (a.exp() * (a - b)).sum(-1).flatten()
            opts = LoadOptions()
            loaded = load_dense_model(base, "cpu", opts)
            loaded.model.set_attn_implementation("eager")
            sites = [s.site_id for s in dense_logical_sites(loaded)]
            captured = {}

            class Sink:
                record = staticmethod(captured.__setitem__)

            hooks = attach_dense_capture_hooks(
                loaded, sites, Sink(), {"tokenizer_and_template_identical": True}
            )
            try:
                loaded.model(ids[None], output_attentions=True)
            finally:
                hooks.remove()
            self.assertEqual(set(captured), set(sites))
            self.assertEqual(
                captured["L00.mlp_act"].shape[-1], config.intermediate_size
            )
            self.assertEqual(captured["L01.output_logits"].shape[-1], config.vocab_size)
            base_head = load_dense_logit_head(base, "cpu", opts)
            diff = [
                dict(key=k, status="byte_identical") for k in base_head.head_tensor_keys
            ]
            profile = Profile()
            profile.load_model = load_dense_model
            corpus = root / "tokens.txt"
            corpus.write_text("5 6 1")
            rows = scan_corpus_path_b(
                base,
                target,
                profile,
                "cpu",
                opts,
                diff,
                corpus_path=corpus,
                session_dir=root,
                iter_windows=lambda path: [CorpusWindow("doc", 0, ids)],
                chunk_size=1,
            )
            for row in rows:
                self.assertLess(
                    abs(row["kl"] - reference[row["token_position"]].item()), 1e-5
                )

    def test_chunk_bound_and_masked_support(self):
        calls = []

        def project(h):
            calls.append(len(h))
            return h

        from explorer.forensics.profile import LogitHeadHandle

        head = LogitHeadHandle(Path("."), ("weight",), {}, project)
        hidden = torch.tensor([[1.0, 0.0, -torch.inf]]).repeat(257, 1)
        rows = compute_chunked_exact_kl(hidden, hidden, head, head, top_k=0)
        self.assertEqual(calls, [256, 256, 1, 1])
        self.assertTrue(all(r["kl"] == 0 and r["max_logit_shift"] == 0 for r in rows))
        with self.assertRaises(ValueError):
            compute_chunked_exact_kl(hidden, hidden, head, head, 257)

    def test_tail_only(self):
        self.exercise("tail")

    def test_softcapping(self):
        self.exercise("softcap")

    def test_output_bias(self):
        self.exercise("bias")

    def test_packed_input_scale(self):
        self.exercise("packed")


if __name__ == "__main__":
    unittest.main()
