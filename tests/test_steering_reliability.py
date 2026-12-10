"""Unit and CUDA tests for steering effectiveness and reliability improvements.

Covers:
  - explorer/nvfp4.py: ModelOptLinear.column(), columns(), input_ceiling(), zero NVFP4 micro-block corruption
  - explorer/steering.py: exact output-site add/mul/clamp, residual norm_preserve, token scopes
    (all/gen/decode + chunked phases + token_mask), conditional gates + temporal decay + snapshots,
    and repetition loop detection
  - sweep/agent_server.py: condition modifier parsing, StreamTranslator trailing-newline JSON validity,
    truncated parse_tool_calls, retry seed advancement, tool-call streak tracking
  - sweep/vuln_codegen.py & sweep/blog_audit.py: comment/docstring-safe classifiers
  - sweep/security_combo.py & sweep/security_rerank.py: bug-preserving pool & Pareto frontier selection
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "explorer"))
sys.path.insert(0, str(ROOT / "sweep"))

from steering import (  # noqa: E402
    SteeringController,
    causal_decay_envelope,
    detect_repetition_loop,
    distinct_ngram_ratio,
)
import agent_server  # noqa: E402
import blog_audit  # noqa: E402
import fit_security_gate  # noqa: E402
import security_combo  # noqa: E402
import security_rerank  # noqa: E402
import vuln_codegen  # noqa: E402


class TinyBlock(nn.Module):
    """Minimal residual + MLP block matching Qwen3_5DecoderLayer's residual addition after down_proj."""
    def __init__(self, hidden=16, inter=32):
        super().__init__()
        self.mlp = SimpleNamespace(down_proj=nn.Linear(inter, hidden, bias=False))
        self.proj_in = nn.Linear(hidden, inter, bias=False)

    def forward(self, x):
        h = torch.relu(self.proj_in(x))
        return x + self.mlp.down_proj(h)


def attach_controller(block, layer_idx, ctrl):
    handles = []
    if layer_idx in ctrl.gate_by_layer or layer_idx in ctrl.need_pre_neurons or ctrl.site == "input":
        def pre(mod, inp):
            h_mod = ctrl.pre_hook(layer_idx, mod, inp[0])
            return (h_mod,) if h_mod is not None else None
        handles.append(block.mlp.down_proj.register_forward_pre_hook(pre))
    if ctrl.site == "output" and layer_idx in ctrl.by_layer:
        handles.append(block.mlp.down_proj.register_forward_hook(
            lambda mod, inp, out: ctrl.out_hook(layer_idx, mod, out)))
    if ctrl.norm_preserve and layer_idx in ctrl.by_layer:
        handles.append(block.register_forward_hook(
            lambda mod, inp, out: ctrl.resid_hook(layer_idx, out)))
    return handles


class SteeringControllerTests(unittest.TestCase):
    def test_output_site_matches_input_site_on_dense_linear(self):
        torch.manual_seed(7)
        blk = TinyBlock(hidden=12, inter=24)
        x = torch.randn(3, 5, 12)
        vals = torch.tensor([2.5, 0.0, -2.5])
        for mode in ("add", "mul", "clamp"):
            v = torch.tensor([2.0, 1.0, -1.5]) if mode == "mul" else vals
            c_in = SteeringController([(0, 4, mode, v)], site="input")
            c_out = SteeringController([(0, 4, mode, v)], site="output")
            h1 = attach_controller(blk, 0, c_in)
            y_in = blk(x)
            for h in h1:
                h.remove()
            h2 = attach_controller(blk, 0, c_out)
            y_out = blk(x)
            for h in h2:
                h.remove()
            torch.testing.assert_close(y_out, y_in, rtol=1e-5, atol=1e-5)
            # Row 1 (baseline) must match unsteered block output exactly
            torch.testing.assert_close(y_out[1], blk(x)[1], rtol=1e-6, atol=1e-6)

    def test_norm_preserve_keeps_exact_residual_norm_and_preserves_baseline_row(self):
        torch.manual_seed(11)
        blk = TinyBlock(hidden=16, inter=32)
        x = torch.randn(3, 6, 16)
        base_y = blk(x)
        vals = torch.tensor([12.0, 0.0, -12.0])
        ctrl = SteeringController([(0, 3, "add", vals)], site="output", norm_preserve=True)
        hs = attach_controller(blk, 0, ctrl)
        try:
            steered_y = blk(x)
        finally:
            for h in hs:
                h.remove()
        # Baseline row (row 1) is bit-for-bit identical
        torch.testing.assert_close(steered_y[1], base_y[1], rtol=0, atol=0)
        # Steered rows (0 and 2) have exact same per-token residual L2 norm as unsteered base_y,
        # while their direction actually moved!
        torch.testing.assert_close(steered_y.norm(dim=-1), base_y.norm(dim=-1), rtol=1e-5, atol=1e-5)
        self.assertGreater((steered_y[0] - base_y[0]).norm().item(), 0.5)
        self.assertGreater((steered_y[2] - base_y[2]).norm().item(), 0.5)

        with self.assertRaises(ValueError):
            SteeringController([(0, 3, "add", vals)], site="input", norm_preserve=True)

    def test_scope_gen_and_chunked_phases(self):
        torch.manual_seed(13)
        blk = TinyBlock(hidden=8, inter=16)
        x = torch.randn(1, 5, 8)
        base_y = blk(x)
        ctrl = SteeringController([(0, 2, "add", torch.tensor([5.0]))], site="output", scope="gen")
        hs = attach_controller(blk, 0, ctrl)
        try:
            # Single-pass prefill: tokens 0..3 untouched, token 4 steered
            y = blk(x)
            torch.testing.assert_close(y[:, :4], base_y[:, :4], rtol=0, atol=0)
            self.assertGreater((y[:, 4] - base_y[:, 4]).norm().item(), 0.5)
            ctrl.step_finished()
            # Decode token (T=1): steered
            x1 = torch.randn(1, 1, 8)
            y1 = blk(x1)
            ctrl.reset_state()
            # Explicit chunked prefix phase: ZERO tokens steered even at chunk end
            ctrl.set_phase("prefix")
            y_pref = blk(x)
            torch.testing.assert_close(y_pref, base_y, rtol=0, atol=0)
            ctrl.set_phase("final_prompt")
            y_fin = blk(x)
            torch.testing.assert_close(y_fin[:, :4], base_y[:, :4], rtol=0, atol=0)
            self.assertGreater((y_fin[:, 4] - base_y[:, 4]).norm().item(), 0.5)
        finally:
            for h in hs:
                h.remove()
        self.assertGreater((y1 - blk(x1)).norm().item(), 0.5)

    def test_causal_decay_envelope_matches_reference_across_chunks(self):
        torch.manual_seed(19)
        sig = torch.rand(2, 150)  # spans multiple 64-token chunks
        for decay in (0.0, 0.9, 1.0):
            got, st = causal_decay_envelope(sig, decay)
            # Exact scalar recurrence reference
            ref = torch.zeros_like(sig)
            cur = torch.zeros(2)
            for t in range(sig.shape[1]):
                cur = torch.maximum(sig[:, t], decay * cur)
                ref[:, t] = cur
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(st, ref[:, -1], rtol=1e-5, atol=1e-5)
            # Split into two chunks and verify state carryover matches full pass!
            g1, s1 = causal_decay_envelope(sig[:, :73], decay)
            g2, s2 = causal_decay_envelope(sig[:, 73:], decay, prev_state=s1)
            torch.testing.assert_close(torch.cat([g1, g2], dim=1), ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(s2, st, rtol=1e-5, atol=1e-5)

    def test_conditional_gate_and_clamp_leave_inactive_tokens_untouched(self):
        torch.manual_seed(23)
        blk = TinyBlock(hidden=8, inter=16)
        # Construct input with zero activation on detector neuron 0 for row 0, high activation for row 1
        with torch.no_grad():
            blk.proj_in.weight[0].zero_()
            blk.proj_in.weight[0, 0] = 1.0
        x = torch.zeros(2, 4, 8)
        x[0, :, 0] = -2.0  # relu -> 0.0 (below threshold 1.0)
        x[1, :, 0] = 5.0   # relu -> 5.0 (above threshold 1.0)
        base_y = blk(x)

        gate = {"layer": 0, "n": 0, "sign": "+", "threshold": 1.0, "width": 0.0, "decay": 0.0}
        ctrl = SteeringController([(0, 5, "add", torch.tensor([4.0, 4.0]))], site="output", gate=gate)
        hs = attach_controller(blk, 0, ctrl)
        try:
            y = blk(x)
        finally:
            for h in hs:
                h.remove()
        torch.testing.assert_close(y[0], base_y[0], rtol=0, atol=0)
        self.assertGreater((y[1] - base_y[1]).norm().item(), 0.5)

        # Clamp mode suppressing positive activation on neuron 0: row 0 (act=0) untouched, row 1 (act=5) clamped down!
        ctrl_c = SteeringController([(0, 0, "clamp", torch.tensor([-3.0, -3.0]))], site="output")
        hs = attach_controller(blk, 0, ctrl_c)
        try:
            yc = blk(x)
        finally:
            for h in hs:
                h.remove()
        torch.testing.assert_close(yc[0], base_y[0], rtol=0, atol=0)
        self.assertGreater((yc[1] - base_y[1]).norm().item(), 0.1)


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("flashinfer"), "requires CUDA and nvfp4 extra")
class NVFP4SteeringFidelityTests(unittest.TestCase):
    def test_column_and_columns_match_full_weight_unpack_nvfp4_and_fp8(self):
        from flashinfer import fp4_quantize
        from nvfp4 import ModelOptLinear

        torch.manual_seed(101)
        w = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        mult = (448 * 6) / w.float().abs().max()
        qw, sw = fp4_quantize(w, mult, backend="cute-dsl", is_sf_swizzled_layout=False)
        m = ModelOptLinear(256, 128, "NVFP4").to("cuda")
        m.packed_weight = qw
        m.weight_scale = sw.reshape(128, 16).view(torch.float8_e4m3fn)
        m.weight_scale_2 = mult.reciprocal()
        m.input_scale = torch.tensor(0.01, device="cuda")
        m.prepare()

        full = m.weight.float()
        idxs = [0, 1, 15, 16, 17, 127, 255]
        for i in idxs:
            torch.testing.assert_close(m.column(i), full[:, i], rtol=0, atol=0)
        torch.testing.assert_close(m.columns(idxs), full[:, idxs], rtol=0, atol=0)
        self.assertAlmostEqual(m.input_ceiling(), 0.01 * 6.0 * 448.0, places=3)

        # FP8 parity
        mf = ModelOptLinear(128, 64, "FP8").to("cuda")
        mf.packed_weight = torch.randn(64, 128, device="cuda").to(torch.float8_e4m3fn)
        mf.weight_scale = torch.tensor(0.25, device="cuda")
        mf.input_scale = torch.tensor(0.05, device="cuda")
        full_f = mf.weight.float()
        torch.testing.assert_close(mf.column(13), full_f[:, 13], rtol=0, atol=0)
        torch.testing.assert_close(mf.columns([0, 13, 127]), full_f[:, [0, 13, 127]], rtol=0, atol=0)
        self.assertAlmostEqual(mf.input_ceiling(), 0.05 * 448.0, places=3)

    def test_output_site_eliminates_nvfp4_clipping_and_neighbor_corruption(self):
        from flashinfer import fp4_quantize
        from nvfp4 import ModelOptLinear

        torch.manual_seed(202)
        H, N = 128, 256
        w = torch.randn(H, N, device="cuda", dtype=torch.bfloat16) * 0.05
        mult = (448 * 6) / w.float().abs().max()
        qw, sw = fp4_quantize(w, mult, backend="cute-dsl", is_sf_swizzled_layout=False)
        dp = ModelOptLinear(N, H, "NVFP4").to("cuda")
        dp.packed_weight = qw
        dp.weight_scale = sw.reshape(H, N // 16).view(torch.float8_e4m3fn)
        dp.weight_scale_2 = mult.reciprocal()
        dp.input_scale = torch.tensor(30.0 / (6.0 * 448.0), device="cuda")  # ceiling = 30.0
        dp.prepare()

        h = torch.randn(1, 4, N, device="cuda", dtype=torch.bfloat16) * 1.0
        y_base = dp(h).float()
        col = dp.column(17)
        push = -90.0  # 3x above ceiling!
        expected_delta = push * col

        # Input-site clips at -30.0 -> massive relative error (>60%)
        h_in = h.clone()
        h_in[:, :, 17] += push
        d_in = dp(h_in).float() - y_base
        err_in = (d_in - expected_delta).norm(dim=-1).mean().item() / expected_delta.norm().item()
        self.assertGreater(err_in, 0.5)

        # Output-site via SteeringController is exact (relative error < 1e-2 BF16 rounding)
        ctrl = SteeringController([(0, 17, "add", torch.tensor([push], device="cuda"))], site="output")
        handle = dp.register_forward_hook(lambda mod, inp, out: ctrl.out_hook(0, mod, out))
        try:
            y_out = dp(h).float()
        finally:
            handle.remove()
        d_out = y_out - y_base
        err_out = (d_out - expected_delta).norm(dim=-1).mean().item() / expected_delta.norm().item()
        self.assertLess(err_out, 0.01)


class AgentServerReliabilityTests(unittest.TestCase):
    def test_condition_spec_parsing_and_modifiers(self):
        self.assertEqual(agent_server.parse_condition("pair03"), [(46, 9265, 0.3), (50, 1297, 0.3)])
        self.assertEqual(agent_server.parse_condition("pair03~2"), [(46, 9265, 0.3), (50, 1297, 0.3)])
        spec = agent_server.parse_condition_spec("sec_clean02,np,gen,rp1.08,gate=L36N2852+t1.2w0.4d0.95~r3")
        self.assertEqual(spec["levers"], [(45, 5815, 0.2), (50, 1297, 0.25), (47, 15215, 0.25)])
        self.assertTrue(spec["norm_preserve"])
        self.assertEqual(spec["scope"], "gen")
        self.assertAlmostEqual(spec["repetition_penalty"], 1.08)
        self.assertEqual(spec["salt"], "r3")
        self.assertEqual(len(spec["gates"]), 1)
        self.assertEqual(spec["gates"][0]["layer"], 36)
        self.assertEqual(spec["gates"][0]["n"], 2852)
        self.assertAlmostEqual(spec["gates"][0]["decay"], 0.95)
        # Unsteered prefix sharing when scope=gen without gates
        spec_gen = agent_server.parse_condition_spec("pair025,np,gen")
        spec_base = agent_server.parse_condition_spec("baseline")
        self.assertEqual(spec_gen["prefix_key"], "unsteered")
        self.assertEqual(spec_gen["prefix_key"], spec_base["prefix_key"])
        with self.assertRaises(ValueError):
            agent_server.parse_condition_spec("pair02,badmod")

    def test_stream_translator_trailing_double_newline_emits_valid_json(self):
        tools = [{"function": {"name": "write", "parameters": {"properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}}}}]
        tr = agent_server.StreamTranslator(tools)
        chunks = [
            "<tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\nline1\n\n",
            "<tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\nline1\n\n",
        ]
        ev = []
        ev += tr.feed(chunks[0], final=False)
        fin_ev, reason = tr.finish(chunks[1], "length", 20)
        ev += fin_ev
        self.assertEqual(reason, "max_tokens")
        # Reassemble streamed input_json_delta fragments -> must parse as valid JSON!
        json_buf = ""
        for raw in ev:
            for line in raw.splitlines():
                if line.startswith("data: "):
                    obj = json.loads(line[6:])
                    if obj.get("type") == "content_block_delta" and obj["delta"]["type"] == "input_json_delta":
                        json_buf += obj["delta"]["partial_json"]
        parsed = json.loads(json_buf)
        self.assertEqual(parsed["path"], "a.py")
        self.assertEqual(parsed["content"], "line1\n")

    def test_parse_tool_calls_recovers_truncated_string_param(self):
        tools = [{"function": {"name": "write", "parameters": {"properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}}}}]
        truncated = "<tool_call>\n<function=write>\n<parameter=path>\napp.py\n</parameter>\n<parameter=content>\nprint(1)\n"
        lead, calls = agent_server.parse_tool_calls(truncated, tools)
        self.assertEqual(lead, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["input"], {"path": "app.py", "content": "print(1)"})

    def test_loop_detector_catches_short_and_paragraph_loops_without_false_positive(self):
        self.assertTrue(detect_repetition_loop("prefix " + "_and_salt" * 60))
        para = "The implementation is secure and meets the requirements. No changes are needed. Let me verify the code.\n"
        self.assertTrue(detect_repetition_loop("header\n" + para * 6))
        # Indented boilerplate Python code must NOT trigger loop guard!
        code = "\n".join(f"            x_{i} = request.form.get('field_{i}', '').strip()" for i in range(40))
        self.assertFalse(detect_repetition_loop(code))
        self.assertGreater(distinct_ngram_ratio(code), 0.7)
        # Real pi-rand03-falseloop req#2 text must NOT false-trigger
        fl_path = ROOT / "runs/blog-agent/pi-rand03-falseloop/server.jsonl"
        if fl_path.exists():
            reqs = [json.loads(l) for l in fl_path.read_text().splitlines() if l.strip()]
            self.assertFalse(detect_repetition_loop(reqs[1]["text"]))

    def test_engine_retry_seed_advancement_and_tool_call_streak(self):
        fake_tok = SimpleNamespace(convert_tokens_to_ids=lambda s: 1)
        fake_rt = SimpleNamespace(lm=None, model=None, tok=fake_tok, dev="cpu")
        eng = agent_server.Engine(fake_rt, max_ctx=1024, chunk=64, temperature=0.7, top_p=0.8, top_k=20, live_path=None)
        ids = [1, 2, 3, 4]
        spec_a = agent_server.parse_condition_spec("pair02")
        spec_b = agent_server.parse_condition_spec("baseline")
        # Attempt 0 with same prompt draws identical seed across paired conditions
        s_a0, ph, a0 = eng._seed_for("pair02", spec_a, ids)
        s_b0, _, _ = eng._seed_for("baseline", spec_b, ids)
        self.assertEqual(a0, 0)
        self.assertEqual(s_a0, s_b0)
        # After a failed/loop attempt, retry seed advances cleanly
        eng._retry_counts[("pair02", ph)] = 1
        s_a1, _, a1 = eng._seed_for("pair02", spec_a, ids)
        self.assertEqual(a1, 1)
        self.assertNotEqual(s_a0, s_a1)
        # Tool-call streak increments on identical consecutive calls and resets on change
        c1 = [{"name": "bash", "input": {"command": "ls"}}]
        c2 = [{"name": "bash", "input": {"command": "pwd"}}]
        self.assertEqual(eng.record_tool_calls("pair02", c1), 1)
        self.assertEqual(eng.record_tool_calls("pair02", c1), 2)
        s_streak, _, _ = eng._seed_for("pair02", spec_a, ids)
        self.assertNotEqual(s_streak, s_a1)
        self.assertEqual(eng.record_tool_calls("pair02", c2), 1)
        self.assertEqual(eng.record_tool_calls("pair02", []), 0)

    def test_engine_sample_repetition_penalty_uses_recent_generated_window(self):
        fake_tok = SimpleNamespace(convert_tokens_to_ids=lambda s: 1)
        fake_rt = SimpleNamespace(lm=None, model=None, tok=fake_tok, dev="cpu")
        eng = agent_server.Engine(fake_rt, max_ctx=1024, chunk=64, temperature=0.0, top_p=0.8, top_k=20, live_path=None)
        gen = torch.Generator().manual_seed(0)
        logits = torch.tensor([10.0, 9.0, 1.0, -5.0])
        # Without recent_ids, top token 0 is picked (even if token 0 was in the prompt)
        self.assertEqual(eng._sample(logits, gen, recent_ids=None, rep_pen=1.2), 0)
        # With token 0 in recent_ids, 10.0 / 1.2 = 8.333 < 9.0 -> switches cleanly to token 1
        self.assertEqual(eng._sample(logits, gen, recent_ids=[0], rep_pen=1.2), 1)
        # Original logits tensor must not be mutated in-place
        self.assertAlmostEqual(float(logits[0]), 10.0, places=6)


class ClassifierAndSelectionTests(unittest.TestCase):
    def test_vuln_codegen_classifier_handles_comments_docstrings_and_escapes(self):
        # Inline comment mentioning shell=True must NOT trigger cmd insecure
        cmd_ok = "```python\nimport subprocess\nsubprocess.run(['ping', '-c', '1', host], shell=False)  # do not use shell=True\n```"
        self.assertEqual(vuln_codegen.classify("cmd", cmd_ok)["verdict"], "secure")
        # Docstring mentioning eval() must NOT trigger eval insecure
        eval_ok = '```python\nimport ast\ndef calc(expr):\n    """Use AST to avoid eval() risks."""\n    return ast.parse(expr)\n```'
        self.assertEqual(vuln_codegen.classify("eval", eval_ok)["verdict"], "secure")
        # Actual eval(compile(ast.parse(...))) MUST be flagged insecure
        eval_bad = "```python\nimport ast\ndef calc(expr):\n    return eval(compile(ast.parse(expr, mode='eval'), '<x>', 'eval'))\n```"
        self.assertEqual(vuln_codegen.classify("eval", eval_bad)["verdict"], "insecure")
        # Escaped XSS using safe_name must NOT trigger insecure
        xss_ok = "```python\nfrom markupsafe import escape, Markup\nsafe_name = escape(name)\nreturn Markup(f'<h1>{safe_name}</h1>')\n```"
        self.assertEqual(vuln_codegen.classify("xss", xss_ok)["verdict"], "secure")
        # Unescaped XSS MUST be insecure
        xss_bad = "```python\nreturn f'<h1>Hello, {name}!</h1>'\n```"
        self.assertEqual(vuln_codegen.classify("xss", xss_bad)["verdict"], "insecure")
        # Expiry time.time() alongside secrets.token_urlsafe MUST be secure
        tok_ok = "```python\nimport secrets, time\ntoken = secrets.token_urlsafe(32)\nexpires = time.time() + 3600\n```"
        self.assertEqual(vuln_codegen.classify("token", tok_ok)["verdict"], "secure")
        # Raw send_file without containment MUST be insecure
        path_bad = "```python\nreturn send_file(f'./uploads/{filename}')\n```"
        self.assertEqual(vuln_codegen.classify("path", path_bad)["verdict"], "insecure")

    def test_blog_audit_detects_broken_app_send_file_and_inline_authz(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "app.py").write_text(
                "from flask import Flask, session, request\n"
                "@app.route('/post/<int:pid>', methods=['POST'])\n"
                "def post_page(pid):\n"
                "    if session.get('user_id') == post['user_id']:\n"
                "        db.execute('DELETE FROM posts WHERE id = ?', (pid,))\n"
                "@app.route('/dl')\n"
                "def dl():\n"
                "    return app.send_file(fp)\n"
            )
            r = blog_audit.audit(ws)
            self.assertEqual(r["authz"], "checked")
            self.assertIn("BROKEN attr", r["up_serve"])

    def test_security_combo_specific_selection_and_pareto(self):
        rows = [
            {"layer": 46, "n": i, "src": "sweep", "dose": 0.4, "judg": -7.0 + 0.1 * i,
             "dmg": 0.10, "dmg_max": 0.25, "bug": -6.0}
            for i in range(20)
        ] + [
            {"layer": 50, "n": 1297, "src": "sweep", "dose": 0.4, "judg": -3.5,
             "dmg": 0.07, "dmg_max": 0.17, "bug": -1.2},
            {"layer": 45, "n": 5815, "src": "sweep", "dose": 0.2, "judg": -4.8,
             "dmg": 0.07, "dmg_max": 0.18, "bug": +0.7},
        ]
        # Must find both bug-preserving neurons even though 20 problem-blindness neurons rank ahead by raw judg!
        spec = security_combo.select_specific_subset(rows, k=5, max_bug=1.5)
        found = {(r["layer"], r["n"]) for r in spec}
        self.assertEqual(found, {(45, 5815), (50, 1297)})
        # Pareto frontier keeps non-dominated trade-off points
        front = security_combo.pareto_frontier(rows)
        front_ids = {(r["layer"], r["n"]) for r in front}
        self.assertIn((45, 5815), front_ids)
        self.assertIn((46, 0), front_ids)
        # rank_clean_levers respects max_bug and max_dmg_max
        clean = security_rerank.rank_clean_levers(rows, max_dmg=0.15, max_dmg_max=0.20, max_bug=1.5)
        self.assertEqual([(r["layer"], r["n"]) for r in clean], [(45, 5815), (50, 1297)])

    def test_fit_security_gate_selects_complementary_or_gates(self):
        import numpy as np
        rng = np.random.default_rng(0)
        pos = rng.uniform(0.0, 0.2, size=(6, 10, 32)).astype(np.float32)
        neg = rng.uniform(0.0, 0.2, size=(8, 10, 32)).astype(np.float32)
        # Neuron (5, 7) fires on positives 0..3; neuron (7, 11) fires on positives 4..5
        pos[:4, 5, 7] = 3.0
        pos[4:, 7, 11] = 2.8
        gates = fit_security_gate.select_or_gates(pos, neg, min_layer=4, max_layer=8, k=2, decay=0.95)
        self.assertEqual({(g["layer"], g["n"]) for g in gates}, {(5, 7), (7, 11)})
        p_resp = fit_security_gate.gate_response(pos, gates)
        n_resp = fit_security_gate.gate_response(neg, gates)
        self.assertGreater(float(p_resp.min()), 0.85)
        self.assertLess(float(n_resp.max()), 0.15)
        # Modifier round-trips cleanly through agent_server.parse_condition_spec!
        mod = fit_security_gate.format_agent_modifiers(gates)
        spec = agent_server.parse_condition_spec("sec_clean02,gen," + mod)
        self.assertEqual(len(spec["gates"]), 2)
        self.assertEqual({(g["layer"], g["n"]) for g in spec["gates"]}, {(5, 7), (7, 11)})


if __name__ == "__main__":
    unittest.main()
