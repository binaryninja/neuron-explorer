"""CPU end-to-end checks with a six-layer, ten-execution looped MoE."""

from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from explorer.forensics.causal import run_aligned_alpha_sweep
from explorer.forensics.corpus_scan import (
    CorpusWindow, compute_chunked_exact_kl, scan_corpus_path_a, scan_corpus_path_b,
)
from explorer.forensics.manifest import read_parquet_rows
from explorer.forensics.non_tensor_diff import TokenizationMismatchError
from explorer.forensics.profile import DeltaSpec, LoadOptions, ModelHandle
from explorer.forensics.profiles import inkling2_dynamic as dyn
from explorer.forensics.profiles import inkling2_loop_trace as trace
from explorer.forensics.profiles import moe_router_dynamic as routing
from explorer.forensics.profiles.inkling2_contract import audit_modeling_source
from explorer.forensics.profiles.inkling2_loop import Inkling2LoopProfile


HEAD_SOURCE = """
class Inkling2LoopSoftcap(nn.Module):
    def __init__(self, cap):
        self.cap = cap
    def forward(self, x):
        return torch.tanh(x / self.cap) * self.cap

class Inkling2LoopForCausalLM(nn.Module):
    def __init__(self, config):
        self.lm_head = nn.Linear(4, 5, bias=False)
        self.cap = Inkling2LoopSoftcap(config.final_logit_softcapping)
    def forward(self, hidden):
        logits = self.lm_head(hidden).float()
        return self.cap(logits)
"""


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_weight = nn.Parameter(torch.eye(4))
        self.gain_weight = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        self.forget_weight = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))

    def forward(self, hidden, previous):
        return (
            F.linear(hidden, self.down_weight) * self.gain_weight
            + previous * self.forget_weight
        )


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq_du = nn.Linear(4, 4)

    def forward(self, x):
        scores = self.wq_du(x) @ x.transpose(-2, -1) / 2
        probs = scores.softmax(-1)
        return probs @ x, probs


class BlockResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.ones(4))

    def forward(self, states):
        stack = torch.stack(states, -2)
        return ((stack @ self.query).softmax(-1).unsqueeze(-1) * stack).sum(-2)


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, 4))
        self.register_buffer("e_score_correction_bias", torch.zeros(8))

    def forward(self, x):
        logits = F.linear(x, self.weight)
        scores = logits.sigmoid()
        ids = (scores + self.e_score_correction_bias).topk(2).indices
        selected = scores.gather(-1, ids)
        return logits, selected / selected.sum(-1, keepdim=True), ids


class Layer(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.self_attn = Attention()
        self.mlp_input = BlockResidual()
        self.router = Router()
        self.experts = nn.Parameter(torch.randn(8, 4, 4) / 2)
        if core:
            self.controllers = nn.ModuleDict(
                {n: Controller() for n in ("attn", "k", "mlp", "v")}
            )

    def forward(self, states):
        x = states[-1]
        attn, _ = self.self_attn(x)
        h = self.mlp_input([*states, attn])
        if hasattr(self, "controllers"):
            h = torch.stack([c(h, 0.25 * x) for c in self.controllers.values()]).mean(0)
        _, w, ids = self.router(h)
        expert = torch.einsum("...d,...kod->...ko", h, self.experts[ids])
        return h + (w.unsqueeze(-1) * expert).sum(-2)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(13, 4)
        self.layers = nn.ModuleList(Layer(2 <= i < 4) for i in range(6))
        self.norm = nn.LayerNorm(4)
        self.unembed = nn.Linear(4, 13)
        self.mtp = nn.Linear(4, 13)

    def hidden(self, ids):
        states = [self.embed(ids)]
        for i in (0, 1, 2, 3, 2, 3, 2, 3, 4, 5):
            states.append(self.layers[i](states[-2:]))
        return self.norm(states[-1])

    def forward(self, ids):
        return self.unembed(self.hidden(ids))


class DynamicTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(731)
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = Model().eval()
        self.cfg = dict(
            num_hidden_layers=6,
            loop_start=2,
            loop_end=4,
            num_loop_passes=3,
            num_experts_per_tok=2,
        )
        self.handle = ModelHandle(
            self.model, self.cfg, self.root, "inkling2_loop", "cpu"
        )
        self.ids = torch.tensor([[1, 3, 5, 7]])

    def test_schedule_and_capture(self):
        large = dyn.inkling2_logical_sites()
        self.assertEqual([s.logical_idx for s in large], list(range(48)))
        self.assertEqual((large[18].physical_layer, large[18].pass_idx), (6, 2))
        sites = dyn.inkling2_logical_sites(self.handle)
        self.assertEqual(
            [s.physical_layer for s in sites], [0, 1, 2, 3, 2, 3, 2, 3, 4, 5]
        )
        requested = [s.site_id for s in sites]
        for kind in ("attn_out", "attn_logits", "router_logits", "controller_state"):
            requested.append("L02.P3." + kind)

        class Sink(dict):
            def record(self, key, value):
                self[key] = value.clone()

        sink = Sink()
        with self.assertRaises(TokenizationMismatchError):
            trace.attach_inkling2_capture_hooks(self.handle, requested, sink)
        hooks = trace.attach_inkling2_capture_hooks(
            self.handle, requested, sink, {"tokenizer_and_template_identical": True}
        )
        try:
            self.model(self.ids)
            self.model(self.ids)
        finally:
            hooks.remove()
        self.assertTrue(set(requested[:-1]) <= sink.keys())
        self.assertEqual(sink["L02.P3.router_logits.topk_ids"].shape[-1], 2)
        self.assertTrue(
            torch.allclose(
                sink["L02.P3.router_logits.topk_weights"].sum(-1),
                torch.ones_like(self.ids).float(),
            )
        )
        self.assertFalse(torch.equal(sink[sites[2].site_id], sink[sites[6].site_id]))
        self.assertIn("L02.P3.controller_state.mlp", sink)
        sink.clear()
        self.model(self.ids)
        self.assertFalse(sink)

    def test_overlays_identity_endpoints_and_sweep(self):
        keys = [
            "layers.2.controllers.attn.gain_weight",
            "layers.2.self_attn.wq_du.weight",
            "layers.2.self_attn.wq_du.bias",
            "embed.weight",
            "unembed.weight",
            "norm.weight",
            "layers.2.router.e_score_correction_bias",
        ]
        original = deepcopy(self.model.state_dict())
        deltas = {
            k: DeltaSpec(torch.full(original[k].shape, 0.002), 1.35) for k in keys
        }
        target = deepcopy(self.model)
        target.load_state_dict(
            {
                k: v.float() + 1.35 * deltas[k].delta if k in deltas else v
                for k, v in original.items()
            }
        )
        folded = dyn.apply_inkling2_folded_overlay(self.handle, deltas, 1)
        try:
            self.assertTrue(torch.equal(target(self.ids), self.model(self.ids)))
        finally:
            folded.restore()
        self.assertTrue(
            all(torch.equal(v, original[k]) for k, v in self.model.state_dict().items())
        )
        with self.assertRaises(ValueError):
            dyn.apply_inkling2_continuous_overlay(self.handle, deltas, 1.0)
        dyn.verify_controller_alpha0_identity(self.handle, deltas, self.ids, self.root)
        continuous = dyn.apply_inkling2_continuous_overlay(self.handle, deltas, 1.0)
        try:
            self.assertEqual(continuous.applied_keys, set(deltas))
            self.assertTrue(self.model(self.ids).isfinite().all())
        finally:
            continuous.restore()
        edits = {keys[0]: deltas[keys[0]]}
        gate = dyn.verify_controller_alpha0_identity(
            self.handle, edits, self.ids, self.root
        )
        self.assertLessEqual(gate["max_abs_logit_diff"], 1e-3)
        self.assertEqual(gate["greedy_token_match_rate"], 1.0)
        self.assertTrue(
            json.loads((self.root / "dynamic/equivalence_check.json").read_text())[
                "controller_alpha0"
            ]["passed"]
        )

        def evaluate(apply, alpha):
            overlay = apply(self.handle, edits, alpha)
            try:
                return self.model(self.ids)[0, 0, 0].item()
            finally:
                overlay.restore()

        sweep = run_aligned_alpha_sweep(
            folded_eval_fn=partial(evaluate, dyn.apply_inkling2_folded_overlay),
            continuous_eval_fn=partial(evaluate, dyn.apply_inkling2_continuous_overlay),
            recipe_scale=1.35,
        )
        self.assertNotEqual(sweep["endpoint_rounding_gap"], 0.0)
        self.assertNotIn("forward", vars(self.model.layers[2].controllers.attn))

    def test_partial_overlay_failure_restores_model(self):
        weight = self.model.layers[2].self_attn.wq_du.weight
        original = weight.detach().clone()
        baseline = self.model(self.ids)
        edits = {
            "layers.2.self_attn.wq_du.weight": DeltaSpec(torch.ones_like(weight)),
            "layers.2.controllers.attn.down_weight": DeltaSpec(torch.zeros(3)),
        }
        with self.assertRaises(ValueError):
            dyn.apply_inkling2_folded_overlay(self.handle, edits, 1.0)
        torch.testing.assert_close(weight, original, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            dyn.verify_controller_alpha0_identity(self.handle, edits, self.ids)
        torch.testing.assert_close(self.model(self.ids), baseline, atol=0, rtol=0)

    def test_delegated_head_and_residual_attention_audit(self):
        for name, operation in [
            ("Block", "attention_interface(self, query, stacked_states, stacked_states, None)"),
            ("Message", "F.scaled_dot_product_attention(query, stacked_states, stacked_states)"),
        ]:
            source = HEAD_SOURCE + f"""
class Inkling2Loop{name}AttentionResidual(nn.Module):
    def forward(self, query, stacked_states):
        return {operation}
"""
            contract = audit_modeling_source(source)
            self.assertEqual(contract.post_head_logit_transforms["transforms"], ["final_logit_softcapping"])
            self.assertTrue(contract.post_head_logit_transforms["verified_from_source"])
            attn = contract.attn_res_equations
            self.assertTrue(attn["verified_from_source"])
            self.assertEqual(attn["aggregation"], "softmax_weighted_block_aggregation")
        for old, new in [
            ("return self.cap(logits)", "return logits"),
            ("self.cap = cap", "self.cap = 2"),
            ("torch.tanh(x / self.cap)", "torch.tanh(x)"),
        ]:
            contract = audit_modeling_source(HEAD_SOURCE.replace(old, new))
            self.assertFalse(contract.post_head_logit_transforms["verified_from_source"])

    def test_default_contract_verifies_pinned_softcap_and_residual_attention(self):
        path = Path(__file__).resolve().parents[1] / "explorer/cache/forensics/inkling2_contract_real.json"
        contract = json.loads(path.read_text())
        self.assertEqual(contract["source_revision"], "transformers==5.26.0")
        self.assertEqual(contract["source_sha256"],
                         "ce9e8398b96e2fd0a4afb4eab5dd182dc4eda810f9e849a3ba7fb3cc29fd387d")
        head = contract["post_head_logit_transforms"]
        self.assertTrue(head["verified_from_source"])
        self.assertEqual(head["transforms"], ["final_logit_softcapping"])
        self.assertTrue(head["final_logit_softcapping"]["applied_in_head_forward"])
        residual = contract["attn_res_equations"]
        self.assertTrue(residual["verified_from_source"])
        self.assertEqual(residual["aggregation"], "softmax_weighted_block_aggregation")

    def test_cap30_bf16_head_matches_path_a_and_b_kl(self):
        profile = Inkling2LoopProfile()
        paths = [self.root / side for side in ("base", "target")]
        configs = [{"final_logit_softcapping": 30., "text_config": {}},
                   {"text_config": {"final_logit_softcapping": 30.}}]
        hidden = torch.tensor([[1., 2., -0.5, 1.], [2., 1., 1., 2.]], dtype=torch.bfloat16)
        weight = torch.tensor([[19, 17, 1, 2], [17, 20, 0, 4], [15, 22, -2, 3]], dtype=torch.bfloat16)
        base_weight, target_weight = weight, weight.roll(1, dims=0)
        ids = torch.arange(len(hidden))
        window = CorpusWindow("doc", 0, ids)
        heads, handles, direct = [], {}, []
        for path, cfg, w in zip(paths, configs, (base_weight, target_weight)):
            path.mkdir()
            (path / "config.json").write_text(json.dumps(cfg))
            save_file({"lm_head.weight": w}, path / "model.safetensors")
            heads.append(profile.load_logit_head(path, "cpu"))
            resident = nn.Module()
            resident.lm_head = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=w.dtype)
            resident.lm_head.weight.data.copy_(w)
            handles[path] = ModelHandle(resident, cfg, path, profile.name, "cpu")
            raw = F.linear(hidden, w).float()
            direct.append(torch.tanh(raw / 30.) * 30.)
            torch.testing.assert_close(heads[-1].project_logits(hidden), direct[-1], rtol=0, atol=0)

        a, b = (logits.log_softmax(-1) for logits in direct)
        expected = (a.exp() * (a - b)).sum(-1)
        self.assertGreater(expected.max().item(), 1e-4)
        scan_options = dict(iter_windows=lambda _: [window], session_dir=self.root,
                            corpus_path=paths[0] / "config.json", capture_hidden=lambda _, ids: hidden[ids],
                            chunk_size=1)
        path_a = scan_corpus_path_a(handles[paths[0]], profile, {}, *heads, **scan_options)
        with patch.object(profile, "load_model", side_effect=lambda path, *_: handles[path]):
            path_b = scan_corpus_path_b(*paths, profile, "cpu", LoadOptions(),
                                        [{"key": "lm_head.weight", "status": "modified"}],
                                        live_head=profile.replay_head, **scan_options)
        for rows in (path_a, path_b):
            self.assertEqual(len(rows), len(expected))
            for row in rows:
                self.assertLess(abs(row["kl"] - expected[row["token_position"]].item()), 1e-5)

    def test_audited_logit_scale_must_be_finite_and_positive(self):
        config = self.root / "config.json"
        contract = {"post_head_logit_transforms": {"verified_from_source": True, "transforms": ["logit_scaling"]}}
        save_file({"lm_head.weight": torch.eye(2)}, self.root / "model.safetensors")
        for scale in (None, False, "2", 0., -1., float("nan"), float("inf")):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "logit_scale"):
                config.write_text(json.dumps({"logit_scale": scale} if scale is not None else {}))
                dyn.load_inkling2_logit_head(self.root, "cpu", LoadOptions(), contract=contract)
        config.write_text(json.dumps({"text_config": {"logit_scale": 1.5}}))
        head = dyn.load_inkling2_logit_head(self.root, "cpu", LoadOptions(), contract=contract)
        hidden = torch.tensor([[1., -2.]])
        torch.testing.assert_close(head.project_logits(hidden), hidden * 1.5)

    def test_head_and_restoration(self):
        head = self.model.unembed
        save_file(
            {"unembed.weight": head.weight, "unembed.bias": head.bias},
            self.root / "model.safetensors",
        )
        (self.root / "config.json").write_text(
            json.dumps({"final_logit_softcapping": 2})
        )
        with self.assertRaises(ValueError):
            dyn.load_inkling2_logit_head(self.root, "cpu", LoadOptions(), contract={
                "post_head_logit_transforms": {"verified_from_source": False}})
        audit = dict(
            verified_from_source=True,
            transforms=["final_logit_softcapping", "lm_head_bias"],
        )
        handle = dyn.load_inkling2_logit_head(
            self.root,
            "cpu",
            LoadOptions(),
            contract={"post_head_logit_transforms": audit},
        )
        h = self.model.hidden(self.ids)
        self.assertTrue(torch.equal(handle.project_logits(h), 2 * (head(h) / 2).tanh()))
        with self.assertRaises(ValueError):
            handle.project_logits(torch.zeros(257, 4))
        replay = compute_chunked_exact_kl(h, h * 2, handle, handle, chunk_size=2)
        lp = handle.project_logits(h).log_softmax(-1)
        lq = handle.project_logits(h * 2).log_softmax(-1)
        torch.testing.assert_close(
            torch.tensor([r["kl"] for r in replay]),
            (lp.exp() * (lp - lq)).sum(-1).flatten(),
        )
        keys = list(self.model.state_dict())
        meta = {
            k: Inkling2LoopProfile().classify_tensor(
                k, self.model.state_dict()[k].shape, "float32"
            )
            for k in keys
        }
        groups = dyn.inkling2_restoration_groups(keys, meta, loop_start=2, loop_end=4)
        self.assertEqual(
            set(groups["moe_routers"]), {k for k in keys if ".router." in k}
        )
        self.assertEqual(len(groups["loop_controllers"]), 24)
        self.assertIn("L03.P3.router_logits", groups["pass_specific_activation_patch"])

    def test_router_metrics_and_coalitions(self):
        a = torch.tensor([[4.0, 3, 2, 1, 0, 0, 0, 0]])
        b = torch.tensor([[0.0, 1, 3, 6, 0, 0, 0, 0]])
        rows = routing.compute_dynamic_routing_metrics(
            {"s": a}, {"s": b}, 2, session_dir=self.root
        )
        row = read_parquet_rows(self.root / "dynamic/router_dynamic.parquet")[0]
        self.assertEqual(row, rows[0])
        self.assertAlmostEqual(
            row["kl"],
            float(F.kl_div(b.log_softmax(-1), a.softmax(-1), reduction="sum")),
            5,
        )
        self.assertGreater(row["jsd"], 0)
        self.assertLess(row["jsd"], 0.694)
        self.assertEqual(
            (row["jaccard_distance"], row["top1_flip"], row["boundary_margin_shift"]),
            (1, 1, 1),
        )
        ids = [x.topk(2).indices.expand(12, 2, 2) for x in (a, b)]
        diff = routing.compute_coactivation_diff(*ids, 8)
        self.assertEqual(tuple(diff["Delta_C"].shape), (8, 8))
        self.assertEqual(diff["Delta_C"][2, 3], 24)
        lift = routing.compute_context_expert_lift(ids[1], ids[0], 8)
        self.assertTrue(lift[3]["significant"])
        self.assertFalse(lift[1]["significant"])

    def test_loop_confirmation(self):
        base = torch.ones(3, 12, 2, 4)
        target = base.clone()
        target[-1] += 0.5
        c = trace.compute_loop_amplification(base, target, [0.0, 0.0])
        b = trace.compute_loop_amplification(base, base, [0.0, 0.0])
        self.assertAlmostEqual(
            c["A_tilde"].mean().item(), torch.tensor(501.0).log().item(), 5
        )
        self.assertAlmostEqual(c["G"].mean().item(), 0.5, 6)
        weights = {
            "v": torch.randn(4),
            "m": torch.randn(4, 5),
            "e": torch.randn(3, 4, 5),
        }

        def evaluate(rotated):
            for k, w in weights.items():
                if w.ndim == 1:
                    torch.testing.assert_close(w.norm(), rotated[k].norm())
                else:
                    torch.testing.assert_close(
                        torch.linalg.svdvals(w), torch.linalg.svdvals(rotated[k])
                    )
            return {2: F.cosine_similarity(weights["v"], rotated["v"], dim=0)}

        rot = trace.run_loop_rotation_controls(weights, range(19), evaluate)
        (sanity,) = trace.confirm_loop_leads({2: c}, {2: b}, rot[:5])
        self.assertEqual(sanity["rotation_p"], 1 / 6)
        self.assertTrue(sanity["sanity_bar"])
        self.assertFalse(sanity["level2"])
        (row,) = trace.confirm_loop_leads({2: c}, {2: b}, rot)
        self.assertTrue(row["level2"])
        two_layers = [
            {**r, "contrasts": {2: r["contrasts"][2], 3: r["contrasts"][2]}}
            for r in rot
        ]
        both = trace.confirm_loop_leads({2: c, 3: c}, {2: b, 3: b}, two_layers)
        self.assertTrue(
            all(r["required_rotations"] == 40 and not r["level2"] for r in both)
        )
        (row,) = trace.confirm_loop_leads({2: {**c, "G": -c["G"]}}, {2: b}, rot)
        self.assertFalse(row["level2"])

    def test_specguard_controls_for_domain_shift(self):
        h = self.model.hidden(torch.randint(13, (24, 4)))
        draft = (
            self.model.mtp(h)
            .reshape(2, 1, 12, 4, 13)
            .expand(-1, 2, -1, -1, -1)
            .detach()
        )
        target = draft.clone()
        target[..., 0] += 2
        target[1, 0, ..., 0] += 8
        rows = trace.compute_specguard_metrics(
            draft, draft, draft, target, top_k=2, session_dir=self.root
        )
        self.assertEqual(
            rows, read_parquet_rows(self.root / "dynamic/specguard.parquet")
        )
        self.assertTrue(all(r["flagged"] == bool(r["group"]) for r in rows))
        self.assertAlmostEqual(rows[0]["acceptance_base"], 1, 5)
        self.assertEqual(rows[0]["draft_kl_base"], 0)
