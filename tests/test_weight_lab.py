"""Independent CPU reference checks for weight overlays and paired research metrics."""
import copy
import math
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "explorer"))
from weight_lab import WeightLab


class TinyTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=[int(piece) for piece in text.split()])

    def decode(self, ids, **kwargs):
        if isinstance(ids, int):
            ids = [ids]
        return " ".join(str(int(i)) for i in ids)


class TinyNorm(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(-0.2, 0.25, hidden))
        self.eps = 1e-6

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * (1 + self.weight)


class TinyMLP(nn.Module):
    def __init__(self, hidden=4, neurons=6):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, neurons, bias=False)
        self.up_proj = nn.Linear(hidden, neurons, bias=False)
        self.down_proj = nn.Linear(neurons, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = TinyNorm(4)
        self.mlp = TinyMLP()

    def forward(self, x):
        return x + self.mlp(self.post_attention_layernorm(x))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(12, 4)
        self.layers = nn.ModuleList([TinyBlock() for _ in range(3)])
        self.norm = TinyNorm(4)

    def forward(self, input_ids, use_cache=False, **kwargs):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(last_hidden_state=self.norm(x))


class TinyRuntime:
    def __init__(self):
        torch.manual_seed(139)
        self.lm = TinyLM().eval()
        self.model = SimpleNamespace(lm_head=nn.Linear(4, 12, bias=False).eval())
        self.tok = TinyTokenizer()
        self.lock = threading.RLock()
        self.dev = "cpu"
        self._push = self._heads = None

    def ensure_loaded(self):
        pass

    def chat_ids(self, text):
        return self.tok(text).input_ids


def edit(layer=1, n=2, projection="down", scale=0.0):
    return {"layer": layer, "n": n, "projection": projection, "scale": scale}


def explicit_edit(lm, edits):
    """An independent reference that actually edits dense matrices in a copy."""
    with torch.no_grad():
        for e in edits:
            weight = getattr(lm.layers[e["layer"]].mlp, e["projection"] + "_proj").weight
            vector = weight[:, e["n"]] if e["projection"] == "down" else weight[e["n"]]
            vector.mul_(e["scale"])


def hook_counts(lm):
    return [(len(m._forward_hooks), len(m._forward_pre_hooks)) for m in lm.modules()]


class WeightLabTests(unittest.TestCase):
    def setUp(self):
        self.rt = TinyRuntime()
        self.lab = WeightLab(self.rt)
        self.ids = torch.tensor([[1, 2, 4, 3, 7]])

    def hidden(self, lm=None):
        with torch.no_grad():
            return (lm or self.rt.lm)(input_ids=self.ids, use_cache=False).last_hidden_state.clone()

    def evaluate(self, edits, **overrides):
        return self.lab.evaluate({"edits": edits, "prompts": [{"label": "fixture", "text": "1 2 4 3 7"}],
                                  "chat": False, "max_tokens": 128, "max_new": 0, **overrides})

    def test_each_projection_matches_an_explicit_matrix_edit(self):
        original = {k: v.clone() for k, v in self.rt.lm.state_dict().items()}
        baseline = self.hidden()
        hooks = hook_counts(self.rt.lm)
        for projection in ("down", "gate", "up"):
            for scale in (0.0, 1.0, -1.0, 1.75):
                with self.subTest(projection=projection, scale=scale):
                    edits = [edit(projection=projection, scale=scale)]
                    reference = copy.deepcopy(self.rt.lm)
                    explicit_edit(reference, edits)
                    with self.lab.edit_context(edits):
                        torch.testing.assert_close(self.hidden(), self.hidden(reference), rtol=2e-6, atol=2e-6)
                    torch.testing.assert_close(self.hidden(), baseline, rtol=0, atol=0)
                    self.assertEqual(hook_counts(self.rt.lm), hooks)
                    for name, value in self.rt.lm.state_dict().items():
                        torch.testing.assert_close(value, original[name], rtol=0, atol=0)

    def test_composed_edits_and_exception_restore_existing_hooks(self):
        handle = self.rt.lm.layers[0].register_forward_hook(lambda module, inputs, output: None)
        self.addCleanup(handle.remove)
        baseline, hooks = self.hidden(), hook_counts(self.rt.lm)
        edits = [edit(0, 1, "down", 0), edit(1, 2, "gate", -1), edit(1, 2, "up", 1.5), edit(2, 4, "down", 2)]
        reference = copy.deepcopy(self.rt.lm)
        explicit_edit(reference, edits)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with self.lab.edit_context(edits):
                torch.testing.assert_close(self.hidden(), self.hidden(reference), rtol=2e-6, atol=2e-6)
                raise RuntimeError("injected")
        self.assertEqual(hook_counts(self.rt.lm), hooks)
        torch.testing.assert_close(self.hidden(), baseline, rtol=0, atol=0)

    def test_invalid_edits_are_rejected_before_installing_hooks(self):
        invalid = [edit(layer=-1), edit(layer=3), edit(n=-1), edit(n=6), edit(projection="bias"),
                   edit(scale=float("nan")), edit(scale=float("inf")), edit(scale=-3.1), edit(scale=3.1)]
        hooks = hook_counts(self.rt.lm)
        for item in invalid:
            with self.subTest(item=item):
                with self.assertRaises((ValueError, TypeError)):
                    with self.lab.edit_context([item]):
                        self.fail("invalid edit accepted")
        with self.assertRaises((ValueError, TypeError)):
            self.lab.validate_edits([edit(), edit()])
        self.assertEqual(hook_counts(self.rt.lm), hooks)

    def test_inspect_histogram_and_norm_describe_the_actual_vector(self):
        for projection in ("down", "gate", "up"):
            with self.subTest(projection=projection):
                value = self.lab.inspect(1, 2, projection, bins=8)
                matrix = getattr(self.rt.lm.layers[1].mlp, projection + "_proj").weight.detach()
                vector = matrix[:, 2] if projection == "down" else matrix[2]
                self.assertEqual(value["shape"], list(matrix.shape))
                self.assertEqual(value["length"], vector.numel())
                self.assertEqual(sum(value["histogram"]["counts"]), vector.numel())
                self.assertEqual(len(value["histogram"]["edges"]), 9)
                self.assertAlmostEqual(value["stats"]["l2"], vector.norm().item(), places=6)
                self.assertAlmostEqual(value["stats"]["mean"], vector.mean().item(), places=6)
                for dimension in value["top_dimensions"]:
                    self.assertAlmostEqual(dimension["value"], vector[dimension["index"]].item(), places=6)

    def test_packed_vectors_decode_without_materializing_a_matrix_property(self):
        class Packed:
            @property
            def weight(self):
                raise AssertionError("vector inspection must not decode a full matrix")

        module = Packed()
        module.algorithm = "NVFP4"
        module.in_features, module.out_features = 32, 4
        module.packed_weight = torch.arange(64, dtype=torch.uint8).reshape(4, 16) * 3
        module.weight_scale = torch.tensor([[0.5, 1], [2, 4], [0.25, 2], [1, 0.5]])
        module.weight_scale_2 = torch.tensor([[0.75]])
        table = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        reference = torch.tensor([[table[(int(module.packed_weight[row, col // 2]) >> (4 * (col % 2))) & 15]
                                   * float(module.weight_scale[row, col // 16]) * 0.75
                                   for col in range(32)] for row in range(4)], dtype=torch.bfloat16).float()
        for col in range(32):
            torch.testing.assert_close(self.lab._vector(module, col, "down"), reference[:, col], rtol=0, atol=0)
        for row in range(4):
            torch.testing.assert_close(self.lab._vector(module, row, "gate"), reference[row], rtol=0, atol=0)
        module.algorithm = "FP8"
        module.packed_weight = torch.linspace(-5, 5, 128).reshape(4, 32).to(torch.float8_e4m3fn)
        module.weight_scale = torch.tensor([[0.3]])
        reference = (module.packed_weight.float() * 0.3).to(torch.bfloat16).float()
        for col in range(32):
            torch.testing.assert_close(self.lab._vector(module, col, "down"), reference[:, col], rtol=0, atol=0)
        for row in range(4):
            torch.testing.assert_close(self.lab._vector(module, row, "up"), reference[row], rtol=0, atol=0)

    def test_connection_before_and_after_match_independent_dot_products(self):
        edits = [edit(0, 2, "down", -0.5), edit(2, 3, "gate", 0), edit(2, 3, "up", 2)]
        result = self.lab.connection({"layer": 0, "n": 2}, {"layer": 2, "n": 3}, edits)
        reference = copy.deepcopy(self.rt.lm)
        explicit_edit(reference, edits)
        for key, lm in (("before", self.rt.lm), ("after", reference)):
            source = lm.layers[0].mlp.down_proj.weight[:, 2].detach()
            gain = 1 + lm.layers[2].post_attention_layernorm.weight.detach()
            for role in ("gate", "up"):
                target = getattr(lm.layers[2].mlp, role + "_proj").weight[3].detach() * gain
                dot = torch.dot(source, target).item()
                cosine = dot / (source.norm().item() * target.norm().item()) if target.norm() > 0 else 0.0
                self.assertAlmostEqual(result[key][role + "_dot"], dot, places=6)
                self.assertAlmostEqual(result[key][role + "_cosine"], cosine, places=6)
            self.assertAlmostEqual(result[key]["product"], result[key]["gate_dot"] * result[key]["up_dot"], places=6)
        for layer in (0, 1):
            with self.assertRaises(ValueError):
                self.lab.connection({"layer": 1, "n": 2}, {"layer": layer, "n": 3})

    def test_metrics_match_direct_full_vocabulary_calculation(self):
        edits = [edit(1, 2, "gate", -2.0), edit(1, 2, "down", 2.5)]
        reference = copy.deepcopy(self.rt.lm)
        explicit_edit(reference, edits)
        with torch.no_grad():
            base = self.rt.model.lm_head(self.hidden())[0].log_softmax(-1)
            changed = self.rt.model.lm_head(self.hidden(reference))[0].log_softmax(-1)
        expected_kl = (base.exp() * (base - changed)).sum(-1)
        targets = self.ids[0, 1:]
        baseline_lp = base[:-1].gather(1, targets[:, None]).flatten()
        edited_lp = changed[:-1].gather(1, targets[:, None]).flatten()
        result = self.evaluate(edits)["prompts"][0]
        metrics = result["metrics"]
        self.assertAlmostEqual(metrics["baseline_nll"], -baseline_lp.mean().item(), places=6)
        self.assertAlmostEqual(metrics["edited_nll"], -edited_lp.mean().item(), places=6)
        self.assertAlmostEqual(metrics["delta_nll"], (baseline_lp - edited_lp).mean().item(), places=6)
        self.assertAlmostEqual(metrics["mean_kl"], expected_kl.mean().item(), places=6)
        self.assertAlmostEqual(metrics["max_kl"], expected_kl.max().item(), places=6)
        expected_flips = (base.argmax(-1) != changed.argmax(-1)).float().mean().item()
        self.assertAlmostEqual(metrics["top1_flip_rate"], expected_flips, places=6)
        token_metrics = result["token_metrics"]
        self.assertIsNone(token_metrics[0]["baseline_logprob"])
        for i, token in enumerate(token_metrics):
            self.assertAlmostEqual(token["kl"], expected_kl[i].item(), places=6)
            if i:
                self.assertAlmostEqual(token["baseline_logprob"], baseline_lp[i - 1].item(), places=6)
                self.assertAlmostEqual(token["edited_logprob"], edited_lp[i - 1].item(), places=6)
        self.assertEqual(result["layers"][0]["relative_rms"], [0.0] * self.ids.shape[1])
        self.assertGreater(max(result["layers"][1]["relative_rms"]), 0)

    def test_noop_reports_zero_impact_and_bounded_layer_data(self):
        result = self.evaluate([edit(scale=1)])["prompts"][0]
        self.assertEqual(result["metrics"]["delta_nll"], 0)
        self.assertEqual(result["metrics"]["mean_kl"], 0)
        self.assertEqual(result["metrics"]["top1_flip_rate"], 0)
        self.assertEqual(len(result["layers"]), 3)
        for layer in result["layers"]:
            self.assertEqual(layer["relative_rms"], [0.0] * self.ids.shape[1])
            self.assertTrue(all(n["delta"] == 0 for n in layer["top_neurons"]))
        self.assertTrue(all(math.isfinite(t["baseline_prob"]) for t in result["next_tokens"]))

    def test_suite_aggregation_weights_metrics_by_their_actual_denominators(self):
        prompts = [{"label": "short", "text": "1 2"}, {"label": "long", "text": "1 2 4 3 7"}]
        result = self.evaluate([edit(scale=-2)], prompts=prompts)
        a, b = [prompt["metrics"] for prompt in result["prompts"]]
        summary = result["summary"]
        self.assertEqual(summary["tokens"], 7)
        self.assertEqual(summary["scored_tokens"], 5)
        for metric in ("baseline_nll", "edited_nll", "delta_nll"):
            self.assertAlmostEqual(summary[metric], (a[metric] + 4 * b[metric]) / 5, places=7)
        for metric in ("mean_kl", "top1_flip_rate"):
            self.assertAlmostEqual(summary[metric], (2 * a[metric] + 5 * b[metric]) / 7, places=7)

    def test_all_inputs_validated_before_any_forward_and_never_truncated(self):
        with patch.object(self.rt.lm, "forward", side_effect=AssertionError("unexpected forward")):
            for text in ("1", "1 2 3 4"):
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, "tokens"):
                    self.evaluate([edit()], max_tokens=3, prompts=[{"text": "1 2"}, {"text": text}])
        with patch.object(self.rt, "ensure_loaded", side_effect=AssertionError("unexpected model load")):
            self.lab.validate_request({"edits": [edit()], "prompts": [{"text": "1 2"}]})

    def test_cancellation_during_a_layer_cleans_all_hooks(self):
        cancel = threading.Event()
        # Installed before the research capture hook, so the first capture sees
        # cancellation part way through a real forward pass.
        handle = self.rt.lm.layers[0].register_forward_hook(lambda *args: cancel.set())
        hooks = hook_counts(self.rt.lm)
        try:
            with self.assertRaises(InterruptedError):
                self.lab.evaluate({"edits": [edit()], "prompts": [{"text": "1 2 3"}]}, cancel=cancel)
            self.assertEqual(hook_counts(self.rt.lm), hooks)
        finally:
            handle.remove()

    def test_failed_evaluation_cleans_captures_and_restores_runtime_state(self):
        baseline, hooks = self.hidden(), hook_counts(self.rt.lm)
        sentinel_push, sentinel_heads = ["saved push"], ["saved head"]
        self.rt._push, self.rt._heads = sentinel_push, sentinel_heads
        calls = 0
        original = self.rt.lm.forward
        def fail_on_edited_pass(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected edited pass failure")
            return original(*args, **kwargs)
        with patch.object(self.rt.lm, "forward", side_effect=fail_on_edited_pass):
            with self.assertRaisesRegex(RuntimeError, "injected edited pass"):
                self.evaluate([edit()])
        self.assertEqual(hook_counts(self.rt.lm), hooks)
        self.assertIs(self.rt._push, sentinel_push)
        self.assertIs(self.rt._heads, sentinel_heads)
        torch.testing.assert_close(self.hidden(), baseline, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
