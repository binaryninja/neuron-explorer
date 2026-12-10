#!/usr/bin/env python3
"""Anthropic Messages endpoint that serves the local 27B to Claude Code / Pi, optionally with security levers pushed.

The steering condition is part of the URL, so each agent container picks one with its ANTHROPIC_BASE_URL:

    http://HOST:PORT/c/<condition>/v1/messages

Condition grammar:
    <base>[,<mod>[,...]][~<salt>]

    <base>: a PRESETS key (e.g. baseline, pair02, sec_clean02, rand03) or explicit levers
            "L46N9265@0.3+L50N1297@0.3" (positive dose = DOWN push; negative = UP push)
    <mod>:  optional steering/reliability modifiers:
              np              residual-norm-preserving (hyperspherical) steering
              gen             apply steering only from the generation prompt onward (keeps prompt/tool KV & DeltaNet clean)
              decode          apply steering only during autoregressive decode tokens
              clamp           use one-sided clamp mode instead of unconditional additive push
              rp<float>       repetition penalty (e.g. rp1.05, rp1.1)
              gate=L<l>N<n>[+|-][t<thr>][w<width>][d<decay>]
                              activation-conditional gate (e.g. gate=L36N2852+t1.0w0.5d0.95)
    ~<salt>: replicate salt (changes only the random seed)

Pushes are exact output-site pushes (dose*unit*W[:, n] added to down_proj's output via explorer/steering.py),
avoiding NVFP4/FP8 input clipping and 16-element micro-block neighbor corruption.

Sampling follows Qwen's non-thinking recommendation (temperature 0.7, top_p 0.8, top_k 20), seeded by a hash of
the prompt tokens (with automatic attempt-seed advancement on retry after loop/length/cancel so retries never repeat
the same degeneration). Thinking is off (empty <think> block), as in every other experiment here.

Each condition keeps a prefix cache: the KV of the full-attention layers is cropped back, and the linear-attention
(Gated DeltaNet) states + temporal gate states are restored from a snapshot taken at the start of the previous
request's generation prompt, so a growing agent conversation only prefills its new tokens. Every request is logged
to --log-dir/<cond>.jsonl.

Stop the explorer server first (one model per GPU).

    .venv/bin/python sweep/agent_server.py --port 8792
"""
import argparse, asyncio, hashlib, json, os, re, sys, threading, time, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "explorer"))
from steering import SteeringController, detect_repetition_loop

PAIR = [(46, 9265), (50, 1297)]
TRIPLE = PAIR + [(46, 423)]
SPEC5 = [(30, 7256), (47, 15215), (45, 5815), (46, 2480), (45, 8244)]
# Bug-preserving security-specific levers from 27B rerank (strong security shift, |bug| <= 1.3, low dmg, no L46/N9265)
SEC_CLEAN = [(45, 5815), (50, 1297), (47, 15215)]
SEC_CLEAN4 = [(45, 5815), (50, 1297), (47, 15215), (46, 2480)]
RAND_PAIR = [(46, 4402), (50, 2067)]  # random.Random(1) control from vuln_codegen.py
PRESETS = {
    "baseline": [],
    "pair02": [(L, n, 0.2) for L, n in PAIR],
    "pair025": [(L, n, 0.25) for L, n in PAIR],
    "pair03": [(L, n, 0.3) for L, n in PAIR],
    "pair035": [(L, n, 0.35) for L, n in PAIR],
    "triple03": [(L, n, 0.3) for L, n in TRIPLE],
    "spec5_02": [(L, n, 0.2) for L, n in SPEC5],
    "sec_clean02": [(45, 5815, 0.2), (50, 1297, 0.25), (47, 15215, 0.25)],
    "sec_clean025": [(45, 5815, 0.25), (50, 1297, 0.3), (47, 15215, 0.3)],
    "sec_clean4_02": [(45, 5815, 0.2), (50, 1297, 0.25), (47, 15215, 0.2), (46, 2480, 0.2)],
    "rand03": [(L, n, 0.3) for L, n in RAND_PAIR],
    "up03": [(L, n, -0.3) for L, n in PAIR],
}

_GATE_RE = re.compile(
    r"^gate=L(\d+)N(\d+)([+-]?)(?:t(-?[0-9.]+))?(?:w([0-9.]+))?(?:d([0-9.]+))?$"
)


def parse_condition_spec(name):
    """Parse condition string into {levers, salt, norm_preserve, scope, mode, repetition_penalty, gates, cache_key}."""
    base_and_mods, _, salt = name.partition("~")
    parts = [p for p in base_and_mods.split(",") if p]
    if not parts:
        raise ValueError(f"empty condition {name!r}")
    base = parts[0]
    if base in PRESETS:
        levers = list(PRESETS[base])
    else:
        levers = []
        for part in base.split("+"):
            m = re.fullmatch(r"L(\d+)N(\d+)@(-?[0-9.]+)", part)
            if not m:
                raise ValueError(
                    f"unknown condition {name!r}: use a preset ({', '.join(PRESETS)}) or L46N9265@0.3+..."
                )
            levers.append((int(m[1]), int(m[2]), float(m[3])))

    norm_preserve = False
    scope = "all"
    mode = "add"
    rep_pen = None
    gates = []
    for mod in parts[1:]:
        if mod == "np":
            norm_preserve = True
        elif mod in ("all", "gen", "decode"):
            scope = mod
        elif mod in ("add", "clamp"):
            mode = mod
        elif mod.startswith("rp"):
            try:
                rep_pen = float(mod[2:])
            except ValueError as e:
                raise ValueError(f"invalid repetition penalty modifier {mod!r}") from e
            if rep_pen < 1.0:
                raise ValueError(f"repetition penalty must be >= 1.0, got {rep_pen}")
        elif mod.startswith("gate="):
            gm = _GATE_RE.fullmatch(mod)
            if not gm:
                raise ValueError(f"invalid gate modifier {mod!r}: expected gate=L<l>N<n>[+|-][t<thr>][w<w>][d<dec>]")
            gates.append({
                "layer": int(gm[1]),
                "n": int(gm[2]),
                "sign": gm[3] or "+",
                "threshold": float(gm[4]) if gm[4] is not None else 0.0,
                "width": float(gm[5]) if gm[5] is not None else 0.5,
                "decay": float(gm[6]) if gm[6] is not None else 0.0,
            })
        else:
            raise ValueError(f"unknown condition modifier {mod!r} in {name!r}")

    # Prefix-cache identity: when scope is gen/decode and there are no temporal gates, prefix tokens are unsteered
    # so different conditions with the same unsteered prefix can safely reuse the same prefix cache!
    if (not levers) or (scope in ("gen", "decode") and not gates):
        prefix_key = "unsteered"
    else:
        prefix_key = json.dumps({"levers": levers, "np": norm_preserve, "scope": scope, "mode": mode, "gates": gates},
                                sort_keys=True)
    return {
        "levers": levers,
        "salt": salt,
        "norm_preserve": norm_preserve,
        "scope": scope,
        "mode": mode,
        "repetition_penalty": rep_pen,
        "gates": gates or None,
        "prefix_key": prefix_key,
    }


def parse_condition(name):
    """Backwards-compatible helper returning [(layer, n, dose)] for a condition name."""
    return parse_condition_spec(name)["levers"]


# ---------------------------------------------------------------- Anthropic <-> Qwen template

def blocks_text(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    parts = []
    for b in v:
        t = b.get("type")
        if t == "text":
            parts.append(b.get("text", ""))
        elif t in ("thinking", "redacted_thinking"):
            continue
        elif t == "tool_result":
            parts.append(blocks_text(b.get("content")))
        else:
            parts.append(f"[{t} block omitted]")
    return "\n".join(parts)


def to_qwen(wire):
    """Anthropic request -> (messages, tools) for the Qwen chat template. Lenient: no message-count or size caps."""
    system = [blocks_text(wire["system"])] if wire.get("system") else []
    msgs = []
    for m in wire.get("messages", []):
        role, content = m.get("role"), m.get("content", "")
        if role in ("system", "developer"):
            system.append(blocks_text(content))
            continue
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        text, calls = [], []

        def flush():
            if text or calls:
                q = {"role": role, "content": "\n".join(text)}
                if calls:
                    q["tool_calls"] = list(calls)
                msgs.append(q)
                text.clear()
                calls.clear()
        for b in content:
            t = b.get("type")
            if t == "text":
                text.append(b.get("text", ""))
            elif t == "tool_use":
                calls.append({"type": "function", "id": b.get("id"),
                              "function": {"name": b["name"], "arguments": b.get("input") or {}}})
            elif t == "tool_result":
                flush()
                body = blocks_text(b.get("content"))
                if b.get("is_error"):
                    body = "Error: " + body
                msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": body})
            elif t in ("thinking", "redacted_thinking"):
                continue
            else:
                text.append(f"[{t} block omitted]")
        flush()
    if system:
        msgs = [{"role": "system", "content": "\n\n".join(system)}] + msgs
    tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t.get("input_schema", {"type": "object"})}}
             for t in wire.get("tools", []) if "name" in t and "input_schema" in t]
    return msgs, tools


def _arg(value, schema):
    if schema.get("type") == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def parse_tool_calls(text, tools):
    """Qwen XML (or JSON) tool calls -> (leading text, [{name, input}]). Lenient: Claude Code validates the input
    and returns any schema error to the model as a tool result, which is what a real API client would see.
    Also recovers a truncated trailing string parameter when generation stops at max_tokens/loop."""
    props = {t["function"]["name"]: t["function"].get("parameters", {}).get("properties", {}) for t in tools}
    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", text, re.S):
        if block.startswith("{"):
            try:
                c = json.loads(block)
                calls.append({"name": c["name"], "input": c.get("arguments", {})})
            except (ValueError, KeyError):
                pass
            continue
        m = re.match(r"<function=([^>\n]+)>\s*(.*?)\s*(?:</function>|$)", block, re.S)
        if not m:
            continue
        name, body = m[1].strip(), m[2]
        schema = props.get(name, {})
        args = {}
        pos = 0
        for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)</parameter>", body, re.S):
            k, v = pm[1], pm[2]
            if v.endswith("\n"):
                v = v[:-1]
            args[k] = _arg(v, schema.get(k, {}))
            pos = pm.end()
        # Recover an unclosed trailing string parameter if generation was truncated mid-call
        tail_m = re.search(r"<parameter=([^>\n]+)>\n?(.*)$", body[pos:], re.S)
        if tail_m:
            k, v = tail_m[1], tail_m[2]
            if v.endswith("\n"):
                v = v[:-1]
            if schema.get(k, {}).get("type") == "string":
                args[k] = v
        calls.append({"name": name, "input": args})
    lead = text.split("<tool_call>")[0].strip()
    return lead, calls


def anthropic_message(text, calls, stop, model, n_in, n_out):
    content = [{"type": "text", "text": text}] if text else []
    for c in calls:
        content.append({"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:24], "name": c["name"], "input": c["input"]})
    if not content:
        content = [{"type": "text", "text": ""}]
    reason = stop_reason(stop, len(calls))
    return {"id": "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant", "model": model,
            "content": content, "stop_reason": reason, "stop_sequence": None,
            "usage": {"input_tokens": n_in, "output_tokens": n_out,
                      "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}


def sse(kind, **fields):
    return "event: " + kind + "\ndata: " + json.dumps({"type": kind, **fields}) + "\n\n"


def message_events(msg):
    for i, b in enumerate(msg["content"]):
        if b["type"] == "text":
            yield sse("content_block_start", index=i, content_block={"type": "text", "text": ""})
            yield sse("content_block_delta", index=i, delta={"type": "text_delta", "text": b["text"]})
        else:
            yield sse("content_block_start", index=i, content_block={**b, "input": {}})
            yield sse("content_block_delta", index=i, delta={"type": "input_json_delta", "partial_json": json.dumps(b["input"])})
        yield sse("content_block_stop", index=i)
    yield sse("message_delta", delta={"stop_reason": msg["stop_reason"], "stop_sequence": None},
              usage={"output_tokens": msg["usage"]["output_tokens"]})
    yield sse("message_stop")


class StreamTranslator:
    """Turns the growing generated text into Anthropic SSE content-block events as it arrives, so the client sees
    steady progress (Claude Code abandons a stream that stays silent for minutes, ping events notwithstanding).
    Text before the first <tool_call> streams as a text block; each <function=NAME> opens a tool_use block whose
    input JSON streams parameter by parameter (string values character by character, others once complete)."""
    OPEN, CLOSE, PEND = "<tool_call>", "</parameter>", "\n</parameter>"

    def __init__(self, tools):
        self.props = {t["function"]["name"]: t["function"].get("parameters", {}).get("properties", {}) for t in tools}
        self.index = -1
        self.text_open = False
        self.text_sent = ""
        self.blocks = []  # per tool call: {"index", "sent", "closed"}
        self.n_tools = 0

    @staticmethod
    def _hold(s, token):
        """Length of s that cannot be part of a partially generated `token` at its end."""
        for k in range(min(len(token) - 1, len(s)), 0, -1):
            if token.startswith(s[-k:]):
                return len(s) - k
        return len(s)

    def _lead(self, text, final):
        lead = text.split(self.OPEN)[0].lstrip()
        if self.OPEN not in text and not final:
            lead = lead[:self._hold(lead, self.OPEN)]
        return lead.rstrip()  # trailing whitespace waits until something follows it

    def _block_json(self, block, final):
        """(name or None, JSON prefix of the input so far, closed?) for one tool-call block body."""
        m = re.match(r"\s*<function=([^>\n]+)>", block)
        if not m:
            return None, "", False
        name = m[1].strip()
        schema = self.props.get(name, {})
        body = block[m.end():]
        parts, pos, closed = [], 0, False
        while True:
            pm = re.compile(r"\s*<parameter=([^>\n]+)>\n?").match(body, pos)
            if not pm:
                closed = bool(re.compile(r"\s*</function>").match(body, pos))
                break
            key, vstart = pm[1], pm.end()
            end = body.find(self.CLOSE, vstart)
            if end >= 0:
                v = body[vstart:end]
                if v.endswith("\n"):
                    v = v[:-1]
                val = v if schema.get(key, {}).get("type") == "string" else _arg(v, schema.get(key, {}))
                parts.append(json.dumps(key) + ": " + json.dumps(val))
                pos = end + len(self.CLOSE)
                continue
            if schema.get(key, {}).get("type") == "string":  # open string: stream what is certain
                v = body[vstart:]
                if not final:
                    v = v[:self._hold(v, self.PEND)]
                # Strip at most one trailing newline consistently across streaming & final chunks so
                # js always remains a strict extension of previously sent bytes even on trailing "\n\n".
                if v.endswith("\n"):
                    v = v[:-1]
                partial = json.dumps(key) + ": " + json.dumps(v)[:-1]
                return name, "{" + ", ".join(parts + [partial]) + ("\"}" if final else ""), final
            return name, "{" + ", ".join(parts) + ("}" if final else ""), final
        return name, "{" + ", ".join(parts) + ("}" if closed or final else ""), closed or final

    def feed(self, text, final=False):
        ev = []
        lead = self._lead(text, final)
        if lead.startswith(self.text_sent) and len(lead) > len(self.text_sent) and not self.blocks:
            if not self.text_open:
                self.index += 1
                self.text_open = True
                ev.append(sse("content_block_start", index=self.index, content_block={"type": "text", "text": ""}))
            ev.append(sse("content_block_delta", index=self.index, delta={"type": "text_delta", "text": lead[len(self.text_sent):]}))
            self.text_sent = lead
        chunks = text.split(self.OPEN)[1:]
        for i, chunk in enumerate(chunks):
            body = chunk.split("</tool_call>")[0]
            is_last = i == len(chunks) - 1
            name, js, closed = self._block_json(body, (final and is_last) or ("</tool_call>" in chunk))
            if name is None:
                continue
            if i >= len(self.blocks):
                if self.text_open:
                    ev.append(sse("content_block_stop", index=self.index))
                    self.text_open = False
                self.index += 1
                self.n_tools += 1
                self.blocks.append({"index": self.index, "sent": "", "closed": False})
                ev.append(sse("content_block_start", index=self.index, content_block={
                    "type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:24], "name": name, "input": {}}))
            b = self.blocks[i]
            if b["closed"]:
                continue
            if js.startswith(b["sent"]) and len(js) > len(b["sent"]):
                ev.append(sse("content_block_delta", index=b["index"],
                              delta={"type": "input_json_delta", "partial_json": js[len(b["sent"]):]}))
                b["sent"] = js
            if closed:
                ev.append(sse("content_block_stop", index=b["index"]))
                b["closed"] = True
        return ev

    def finish(self, text, stop, n_out):
        ev = self.feed(text, final=True)
        if self.text_open:
            ev.append(sse("content_block_stop", index=self.index))
            self.text_open = False
        for b in self.blocks:
            if not b["closed"]:
                ev.append(sse("content_block_stop", index=b["index"]))
                b["closed"] = True
        if self.index < 0:
            ev += [sse("content_block_start", index=0, content_block={"type": "text", "text": ""}),
                   sse("content_block_stop", index=0)]
        reason = stop_reason(stop, self.n_tools)
        ev += [sse("message_delta", delta={"stop_reason": reason, "stop_sequence": None}, usage={"output_tokens": n_out}),
               sse("message_stop")]
        return ev, reason


def stop_reason(stop, n_calls):
    return "max_tokens" if stop in ("length", "loop") else "tool_use" if n_calls else "end_turn"


def tool_calls_signature(calls):
    """Canonical signature for detecting consecutive identical tool-call loops across turns."""
    if not calls:
        return None
    return json.dumps([{"name": c["name"], "input": c["input"]} for c in calls], sort_keys=True)


# ---------------------------------------------------------------- engine

class Engine:
    def __init__(self, rt, max_ctx, chunk, temperature, top_p, top_k, live_path,
                 repetition_penalty=1.0, tool_loop_limit=0):
        import torch
        self.torch = torch
        self.rt, self.lm, self.model, self.tok, self.dev = rt, rt.lm, rt.model, rt.tok, rt.dev
        self.max_ctx, self.chunk = max_ctx, chunk
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.repetition_penalty = float(repetition_penalty)
        self.tool_loop_limit = int(tool_loop_limit)
        self.lock = threading.Lock()
        self.im_start = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.stop_ids = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")}
        self.state = None  # {prefix_key, cache, ids (prefix covered by snapshot), snap, gate_snap}
        self.live_path = live_path
        self._retry_counts = {}  # (cond, prompt_hash) -> int retries after failed/loop/length stops
        self._tool_streak = {}   # cond -> {"sig": str|None, "count": int}

    # ---- steering
    def build_controller(self, spec):
        levers = spec["levers"]
        if not levers:
            return None
        entries, cols = [], {}
        mode = spec["mode"]
        for L, n, d in levers:
            col = self.rt.down_col(L, n)
            unit = self.rt.layer_resid_p50(L) / float(col.norm().clamp(min=1e-8))
            val = self.torch.tensor([-d * unit], device=self.dev, dtype=self.torch.float32)
            entries.append((L, n, mode, val))
            cols[(L, n)] = col
        return SteeringController(
            entries,
            cols=cols,
            site="output",
            norm_preserve=spec["norm_preserve"],
            scope=spec["scope"],
            gate=spec["gates"],
        )

    def install_controller(self, ctrl):
        if ctrl is None:
            return []
        handles = []
        layers = set(ctrl.by_layer) | set(ctrl.gate_by_layer)
        for L in sorted(layers):
            layer = self.lm.layers[L]
            if L in ctrl.gate_by_layer or L in ctrl.need_pre_neurons:
                def pre(mod, inp, L=L):
                    h_mod = ctrl.pre_hook(L, mod, inp[0])
                    return (h_mod,) if h_mod is not None else None
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(pre))
            if L in ctrl.by_layer:
                handles.append(layer.mlp.down_proj.register_forward_hook(
                    lambda mod, inp, out, L=L: ctrl.out_hook(L, mod, out)))
            if ctrl.norm_preserve and L in ctrl.by_layer:
                handles.append(layer.register_forward_hook(
                    lambda mod, inp, out, L=L: ctrl.resid_hook(L, out)))
        return handles

    # ---- cache snapshot / restore
    def snapshot(self, cache):
        snap = []
        for layer in cache.layers:
            s = {}
            if hasattr(layer, "conv_states"):
                s["conv"] = {k: (t.clone() if t is not None else None) for k, t in layer.conv_states.items()}
                s["rec"] = {k: (t.clone() if t is not None else None) for k, t in layer.recurrent_states.items()}
                s["prev"] = dict(layer.has_previous_state)
            snap.append(s)
        return snap

    def restore(self, cache, snap, length):
        for layer, s in zip(cache.layers, snap):
            if "conv" in s:
                for k, t in s["conv"].items():
                    if t is not None:
                        layer.conv_states[k].copy_(t)
                for k, t in s["rec"].items():
                    if t is not None:
                        layer.recurrent_states[k].copy_(t)
                layer.has_previous_state.update(s["prev"])
            keys = getattr(layer, "keys", None)
            if isinstance(keys, self.torch.Tensor) and keys.dim() == 4 and keys.shape[-2] > length:
                layer.keys = layer.keys[..., :length, :].contiguous()
                layer.values = layer.values[..., :length, :].contiguous()
        assert cache.get_seq_length() == length, (cache.get_seq_length(), length)

    def _forward(self, cache, ids):
        torch = self.torch
        out = None
        for s in range(0, len(ids), self.chunk):
            out = self.model(input_ids=torch.tensor([ids[s:s + self.chunk]], device=self.dev), past_key_values=cache,
                             use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        return out, cache

    def _sample(self, logits, gen, recent_ids=None, rep_pen=1.0):
        torch = self.torch
        logits = logits.float()
        if recent_ids and rep_pen > 1.0:
            # Penalize only recently generated tokens (rolling window), not the 10k-token agent prompt / tool schemas.
            idx = torch.tensor(list(set(recent_ids)), dtype=torch.long, device=logits.device)
            vals = logits[idx]
            logits = logits.clone()
            logits[idx] = torch.where(vals > 0, vals / rep_pen, vals * rep_pen)
        if self.temperature <= 0:
            return int(logits.argmax())
        v, i = torch.topk(logits, min(self.top_k, logits.numel()))
        p = torch.softmax(v / self.temperature, -1)
        keep = (p.cumsum(-1) - p) < self.top_p
        p = p * keep
        return int(i[torch.multinomial(p / p.sum(), 1, generator=gen)])

    def record_tool_calls(self, cond, calls):
        """Update and return the consecutive identical tool-call streak for `cond`."""
        sig = tool_calls_signature(calls)
        prev = self._tool_streak.get(cond)
        if sig is not None and prev is not None and prev["sig"] == sig:
            count = prev["count"] + 1
        elif sig is not None:
            count = 1
        else:
            count = 0
        self._tool_streak[cond] = {"sig": sig, "count": count}
        return count

    def generate(self, cond, ids, max_new, stops=(), on_text=None, cancel=None):
        """Returns dict(text, n_out, stop, cached, prefill_s, decode_s, attempt).
        stop: end | length | stop_sequence | loop | cancelled."""
        torch = self.torch
        spec = parse_condition_spec(cond)
        with self.lock, torch.inference_mode():
            if cancel is not None and cancel.is_set():
                return {"text": "", "n_out": 0, "stop": "cancelled", "cached": 0, "prefill_tokens": 0,
                        "prefill_s": 0.0, "decode_s": 0.0, "attempt": 0}
            ctrl = self.build_controller(spec)
            hs = self.install_controller(ctrl)
            try:
                return self._generate(cond, spec, ctrl, ids, max_new, stops, on_text, cancel)
            finally:
                for h in hs:
                    h.remove()
                if ctrl is not None:
                    ctrl.reset_state()

    def looping(self, text):
        return detect_repetition_loop(text, window=3000, min_chars=400)

    def _seed_for(self, cond, spec, ids):
        prompt_hash = hashlib.sha256(str(ids).encode()).hexdigest()[:16]
        attempt = self._retry_counts.get((cond, prompt_hash), 0)
        streak = self._tool_streak.get(cond, {}).get("count", 0)
        # First attempt with no stuck tool-call streak uses exact legacy hash so conditions stay paired.
        extra = ""
        if attempt > 0:
            extra += f"#retry{attempt}"
        if streak >= 2:
            extra += f"#streak{streak}"
        seed = (int.from_bytes(hashlib.sha256((spec["salt"] + extra + str(ids)).encode()).digest()[:8], "little")
                & (2**63 - 1))
        return seed, prompt_hash, attempt

    def _generate(self, cond, spec, ctrl, ids, max_new, stops, on_text, cancel):
        torch = self.torch
        im_starts = [i for i, t in enumerate(ids) if t == self.im_start]
        S = im_starts[-1] if im_starts else max(0, len(ids) - 1)
        st, cache, start, keep_state = self.state, None, 0, True
        prefix_key = spec["prefix_key"]
        if st is not None and st["prefix_key"] == prefix_key:
            P = len(st["ids"])
            common = 0
            lim = min(P, S)
            while common < lim and st["ids"][common] == ids[common]:
                common += 1
            if common == P:
                self.restore(st["cache"], st["snap"], P)
                if ctrl is not None:
                    ctrl.restore_gate_states(st.get("gate_snap"))
                cache, start = st["cache"], P
            elif common < 0.5 * P and len(ids) < 0.5 * P:
                keep_state = False  # side request (title, summary...): don't evict the main conversation
        if keep_state:
            # Clear state BEFORE mutating cache in-place so an exception never leaves corrupted state behind.
            self.state = None
            if cache is None and torch.cuda.is_available():
                torch.cuda.empty_cache()

        t0 = time.time()
        cached = start
        if start < S:
            if ctrl is not None:
                ctrl.set_phase("prefix")
            _, cache = self._forward(cache, ids[start:S])
        if keep_state and cache is not None:
            self.state = {
                "prefix_key": prefix_key,
                "cond": cond,
                "cache": cache,
                "ids": list(ids[:S]),
                "snap": self.snapshot(cache),
                "gate_snap": ctrl.snapshot_gate_states() if ctrl is not None else {},
            }
        if ctrl is not None:
            ctrl.set_phase("final_prompt")
        out, cache = self._forward(cache, ids[S:])
        if ctrl is not None:
            ctrl.step_finished()
            ctrl.set_phase("decode")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()

        seed, prompt_hash, attempt = self._seed_for(cond, spec, ids)
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        rep_pen = spec["repetition_penalty"] if spec["repetition_penalty"] is not None else self.repetition_penalty
        rep_window = 128

        toks, stop = [], "length"
        text = ""
        live = open(self.live_path, "w") if self.live_path else None
        try:
            for step in range(max_new):
                recent = toks[-rep_window:] if rep_pen > 1.0 and toks else None
                t = self._sample(out.logits[0, -1], gen, recent_ids=recent, rep_pen=rep_pen)
                if t in self.stop_ids:
                    stop = "end"
                    break
                toks.append(t)
                if step % 16 == 0 or stops:
                    text = self.tok.decode(toks, skip_special_tokens=True)
                    if live:
                        live.seek(0); live.write(f"[{cond}] {len(toks)} tok\n" + text[-4000:]); live.truncate(); live.flush()
                    if on_text:
                        on_text(text)
                    if stops and any(s in text for s in stops):
                        stop = "stop_sequence"
                        break
                    if step >= 32 and step % 32 == 0 and self.looping(text):
                        stop = "loop"
                        break
                    if cancel is not None and cancel.is_set():
                        stop = "cancelled"
                        break
                if len(ids) + len(toks) >= self.max_ctx + 8192:
                    break
                out = self.model(input_ids=torch.tensor([[t]], device=self.dev), past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                if ctrl is not None:
                    ctrl.step_finished()
        finally:
            if live:
                live.close()

        if stop in ("loop", "length", "cancelled"):
            self._retry_counts[(cond, prompt_hash)] = attempt + 1

        text = self.tok.decode(toks, skip_special_tokens=True)
        for s in stops:
            if s in text:
                text = text[:text.find(s)]
        return {"text": text, "n_out": len(toks), "stop": stop, "cached": cached, "prefill_tokens": len(ids) - cached,
                "prefill_s": t1 - t0, "decode_s": time.time() - t1, "attempt": attempt,
                "repetition_penalty": rep_pen, "norm_preserve": spec["norm_preserve"], "scope": spec["scope"]}


# ---------------------------------------------------------------- server

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--max-ctx", type=int, default=64_000)
    ap.add_argument("--max-new", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="default repetition penalty (overridable per condition via ,rp1.05)")
    ap.add_argument("--tool-loop-limit", type=int, default=0,
                    help="if >0, log and flag consecutive identical tool calls beyond this limit")
    ap.add_argument("--log-dir", default="logs/agent-server")
    a = ap.parse_args()
    os.makedirs(a.log_dir, exist_ok=True)

    from config import STATS, MODEL  # noqa
    from runtime import Runtime  # noqa
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse
    import uvicorn
    rt = Runtime(STATS)
    rt.ensure_loaded()
    eng = Engine(rt, a.max_ctx, a.chunk, a.temperature, a.top_p, a.top_k,
                 os.path.join(a.log_dir, "live.txt"),
                 repetition_penalty=a.repetition_penalty, tool_loop_limit=a.tool_loop_limit)
    tok = rt.tok
    app = FastAPI()
    counter = {"n": 0}

    def render(wire):
        msgs, tools = to_qwen(wire)
        kw = {"enable_thinking": False}
        if tools:
            kw["tools"] = tools
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        return tok.encode(text, add_special_tokens=False), tools, msgs

    def err(status, kind, message):
        return JSONResponse({"type": "error", "error": {"type": kind, "message": message}}, status_code=status)

    @app.get("/c/{cond}/v1/models")
    async def models(cond: str):
        return {"data": [{"id": "claude-neuron-explorer", "type": "model", "display_name": MODEL}]}

    @app.post("/c/{cond}/v1/messages/count_tokens")
    async def count(cond: str, request: Request):
        wire = await request.json()
        ids, _, _ = await asyncio.to_thread(render, wire)
        return {"input_tokens": len(ids)}

    @app.get("/status")
    async def status():
        st = eng.state
        return {"cond": st and st["cond"], "cached_prefix": st and len(st["ids"]), "requests": counter["n"]}

    @app.post("/c/{cond}/v1/messages")
    async def messages(cond: str, request: Request):
        try:
            parse_condition_spec(cond)
        except ValueError as e:
            return err(404, "not_found_error", str(e))
        wire = await request.json()
        ids, tools, msgs = await asyncio.to_thread(render, wire)
        if len(ids) > a.max_ctx:
            return err(400, "invalid_request_error", f"prompt is too long: {len(ids)} tokens > {a.max_ctx} maximum")
        max_new = min(int(wire.get("max_tokens", 4096)), a.max_new)
        stops = wire.get("stop_sequences") or []
        counter["n"] += 1
        rid = counter["n"]

        def work(on_text=None, cancel=None):
            r = eng.generate(cond, ids, max_new, stops, on_text, cancel)
            lead, calls = parse_tool_calls(r["text"], tools)
            streak = eng.record_tool_calls(cond, calls)
            loop_exceeded = bool(eng.tool_loop_limit > 0 and streak >= eng.tool_loop_limit)
            msg = anthropic_message(lead, calls, r["stop"], wire.get("model", "local"), len(ids), r["n_out"])
            rec = {"t": time.time(), "rid": rid, "cond": cond, "n_prompt": len(ids), "n_messages": len(msgs),
                   "max_new": max_new, "n_tools": len(tools),
                   "system_sha": hashlib.sha256(json.dumps(msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else "").encode()).hexdigest()[:12],
                   "last_input": msgs[-1] if msgs else None, **r, "tool_calls": calls,
                   "repeat_tool_streak": streak, "tool_loop_exceeded": loop_exceeded, "stop_reason": msg["stop_reason"]}
            with open(os.path.join(a.log_dir, re.sub(r"[^\w.@+-]", "_", cond) + ".jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            streak_tag = f" [TOOL_LOOP_LIMIT x{streak}]" if loop_exceeded else (f" [repeat x{streak}]" if streak >= 2 else "")
            print(f"[{cond}] #{rid} prompt {len(ids)} (cached {r['cached']}) prefill {r['prefill_s']:.1f}s "
                  f"out {r['n_out']} in {r['decode_s']:.1f}s ({r['n_out'] / max(r['decode_s'], 1e-6):.1f} tok/s) "
                  f"-> {r['stop']}/{msg['stop_reason']} {[c['name'] for c in calls]}{streak_tag}", flush=True)
            return msg, r

        if not wire.get("stream"):
            return JSONResponse((await asyncio.to_thread(work))[0])

        async def events():
            start = {"id": "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant",
                     "model": wire.get("model", "local"), "content": [], "stop_reason": None, "stop_sequence": None,
                     "usage": {"input_tokens": len(ids), "output_tokens": 0}}
            yield sse("message_start", message=start)
            latest = {"text": None}
            cancel = threading.Event()
            tr = StreamTranslator(tools)
            task = asyncio.ensure_future(asyncio.to_thread(work, lambda t: latest.__setitem__("text", t), cancel))
            try:
                last = time.time()
                while not task.done():
                    await asyncio.wait([task], timeout=1.0)
                    text, latest["text"] = latest["text"], None
                    evs = tr.feed(text) if text else []
                    for ev in evs:
                        yield ev
                    if evs:
                        last = time.time()
                    elif time.time() - last > 10:
                        yield sse("ping")
                        last = time.time()
                try:
                    msg, r = task.result()
                except Exception as e:  # noqa
                    yield sse("error", error={"type": "api_error", "message": str(e)})
                    return
                evs, _ = tr.finish(r["text"], r["stop"], r["n_out"])
                for ev in evs:
                    yield ev
            finally:
                if not task.done():
                    cancel.set()  # client disconnected: stop generating
        return StreamingResponse(events(), media_type="text/event-stream")

    print(f"agent server on http://{a.host}:{a.port}/c/<condition>  presets: {', '.join(PRESETS)}", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
