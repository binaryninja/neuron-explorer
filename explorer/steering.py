"""Exact, quantized-safe activation steering for Qwen3.5/3.8 models.

Why output-site steering?
On ModelOpt NVFP4/FP8 checkpoints, adding a steering push at down_proj's *input* suffers two artifacts:
  1. Hard clipping at the layer's calibrated amax (FP8: 448*input_scale, NVFP4: 6*448*input_scale).
  2. In NVFP4 (16-element shared block scaling), a large push to neuron n inflates the block scale of its
     15 neighboring neurons, crushing their activations toward zero even below the global clipping ceiling.

Applying steering as a floating-point residual correction at down_proj's *output* (out + delta * W[:, n] for
add, out + (scale - 1) * h_n * W[:, n] for mul) is exact at every dose and leaves all 15 neighbors untouched.

Reliability controls supported here:
  - site: "output" (exact, default) or "input" (legacy pre-hook mutation for reproduction).
  - norm_preserve: rescales steered residual vectors back to their exact unsteered L2 norm at the block
    output, keeping downstream RMSNorm denominators invariant and preventing feature attenuation / loops.
  - scope: "all" (every token), "gen" (last prompt token + all generated tokens, preserving prompt/tool KV
    and Gated-DeltaNet recurrent state), or "decode" (only single-token autoregressive decode steps).
  - gate: optional activation-conditional gate spec (or list of specs) so pushes fire only when designated
    detector neuron(s) activate, with optional leaky temporal decay across tokens.
  - mode: "add" (additive), "mul" (multiplicative), or "clamp" (one-sided suppression/boost only when active).
"""
import re
from dataclasses import dataclass

import torch


VALID_SITES = ("output", "input")
VALID_SCOPES = ("all", "gen", "decode")
VALID_MODES = ("add", "mul", "clamp")


@dataclass
class GateSpec:
    layer: int
    n: int
    sign: str = "+"
    threshold: float = 0.0
    width: float = 0.5
    decay: float = 0.0

    @classmethod
    def from_obj(cls, obj):
        if isinstance(obj, cls):
            return obj
        if not isinstance(obj, dict):
            raise ValueError(f"gate spec must be a dict, got {type(obj).__name__}")
        sign = str(obj.get("sign", "+"))
        if sign not in ("+", "-"):
            raise ValueError(f"gate sign must be '+' or '-', got {sign!r}")
        width = float(obj.get("width", 0.5))
        if width < 0:
            raise ValueError(f"gate width must be >= 0, got {width}")
        decay = float(obj.get("decay", 0.0))
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"gate decay must be in [0, 1], got {decay}")
        return cls(
            layer=int(obj["layer"]),
            n=int(obj["n"]),
            sign=sign,
            threshold=float(obj.get("threshold", 0.0)),
            width=width,
            decay=decay,
        )


def parse_gates(gate):
    """Normalize None, a single gate dict/GateSpec, or a list of gate dicts/GateSpecs -> (list[GateSpec], combine)."""
    if gate is None:
        return [], "max"
    combine = "max"
    if isinstance(gate, dict) and "gates" in gate:
        combine = str(gate.get("combine", "max"))
        items = gate["gates"]
    elif isinstance(gate, (list, tuple)):
        items = gate
    else:
        items = [gate]
    if combine not in ("max", "mean", "min"):
        raise ValueError(f"gate combine must be 'max', 'mean', or 'min', got {combine!r}")
    return [GateSpec.from_obj(x) for x in items], combine


def causal_decay_envelope(signal, decay, prev_state=None):
    """Causal leaky-max envelope g[t] = max(signal[t], decay * g[t-1]) along dim=1 for signal [B, T].

    Returns (envelope [B, T], new_state [B]).
    """
    B, T = signal.shape
    if decay <= 0.0:
        return signal, signal[:, -1].detach()
    if T == 1:
        if prev_state is None:
            out = signal
        else:
            out = torch.maximum(signal, (decay * prev_state).unsqueeze(1))
        return out, out[:, -1].detach()
    if decay == 1.0:
        if prev_state is not None:
            first = torch.maximum(signal[:, :1], prev_state.unsqueeze(1))
            seq = torch.cat([first, signal[:, 1:]], dim=1)
        else:
            seq = signal
        out = torch.cummax(seq, dim=1).values
        return out, out[:, -1].detach()
    # Chunked exact scan: within each block of size C, compute max_{j<=i} decay^(i-j) * x[j] with C-1 vectorized
    # shifts, then carry the block boundary state across blocks (so 20k tokens takes ~300 ops instead of 20k).
    C = 64
    state = prev_state if prev_state is not None else torch.zeros(B, device=signal.device, dtype=signal.dtype)
    chunks = []
    pow_cache = None
    for s in range(0, T, C):
        blk = signal[:, s:s + C]
        L = blk.shape[1]
        if pow_cache is None or pow_cache.shape[0] != L:
            idx = torch.arange(L, device=signal.device, dtype=signal.dtype)
            # M[i, j] = decay^(i - j) for j <= i else 0
            diff = idx[:, None] - idx[None, :]
            pow_cache = torch.where(diff >= 0, torch.pow(torch.tensor(decay, device=signal.device, dtype=signal.dtype),
                                                         diff.clamp(min=0)), torch.zeros_like(diff))
            carry_pow = torch.pow(torch.tensor(decay, device=signal.device, dtype=signal.dtype), idx + 1)
        # [B, L, L] max over j <= i
        local = (blk[:, None, :] * pow_cache[None, :, :]).max(dim=-1).values
        carried = state[:, None] * carry_pow[None, :]
        blk_out = torch.maximum(local, carried)
        chunks.append(blk_out)
        state = blk_out[:, -1]
    out = torch.cat(chunks, dim=1)
    return out, state.detach()


def decode_down_col(module, n):
    """Fast float32 column decode for either ModelOptLinear or dense nn.Linear."""
    if hasattr(module, "column"):
        return module.column(n)
    return module.weight[:, int(n)].detach().float()


def decode_down_cols(module, indices):
    """Fast float32 multi-column decode [hidden, K] for either ModelOptLinear or dense nn.Linear."""
    if hasattr(module, "columns"):
        return module.columns(indices)
    idx = torch.as_tensor(indices, device=module.weight.device, dtype=torch.long)
    return module.weight[:, idx].detach().float()


class SteeringController:
    """Manages per-forward exact steering pushes, conditional gates, token scopes, and residual norm preservation.

    Entries are tuples `(layer, n, mode, vals)` where:
      - `layer`: int
      - `n`: int neuron index, or None for whole-layer MLP scaling (mode="mul" only)
      - `mode`: "add" | "mul" | "clamp"
      - `vals`: 1D float tensor of shape [B] giving per-batch-row magnitude/multiplier
        (in raw activation units for add/clamp, or scalar multiplier for mul).
    Optional `cols`: dict `(layer, n) -> float32 tensor [hidden]` pre-decoded down_proj columns.
    """

    def __init__(
        self,
        entries,
        cols=None,
        site="output",
        norm_preserve=False,
        scope="all",
        gate=None,
    ):
        if site not in VALID_SITES:
            raise ValueError(f"site must be one of {VALID_SITES}, got {site!r}")
        if scope not in VALID_SCOPES:
            raise ValueError(f"scope must be one of {VALID_SCOPES}, got {scope!r}")
        if norm_preserve and site != "output":
            raise ValueError("norm_preserve=True requires site='output'")
        self.site = site
        self.norm_preserve = bool(norm_preserve)
        self.scope = scope
        self.gates, self.gate_combine = parse_gates(gate)

        self.by_layer = {}
        self.need_pre_neurons = {}  # layer -> set of neuron indices whose raw activation must be captured
        for layer, n, mode, vals in entries:
            if mode not in VALID_MODES:
                raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
            if n is None and mode != "mul":
                raise ValueError("a whole-layer MLP push must be mode 'mul'")
            self.by_layer.setdefault(int(layer), []).append((n, mode, vals))
            if n is not None and mode in ("mul", "clamp"):
                self.need_pre_neurons.setdefault(int(layer), set()).add(int(n))

        self.gate_by_layer = {}
        for idx, g in enumerate(self.gates):
            self.gate_by_layer.setdefault(g.layer, []).append((idx, g))

        self.cols = dict(cols or {})
        self._pre_acts = {}        # (layer, n) -> float32 [B, T]
        self._last_delta = {}      # layer -> float32 [B, T, H] (for norm_preserve at block output)
        self._gate_values = {}     # gate_idx -> float32 [B, T]
        self._gate_states = {}     # gate_idx -> float32 [B] (persists across decode steps)
        self._prefill_done = False
        self._phase = None         # optional explicit phase: "prefix" | "final_prompt" | "decode"
        self._token_mask = None    # optional explicit [B, T, 1] float mask (e.g. teacher-forced Evaluator batches)

    def reset_state(self):
        """Reset temporal gate envelopes and prefill tracking between independent generations."""
        self._pre_acts.clear()
        self._last_delta.clear()
        self._gate_values.clear()
        self._gate_states.clear()
        self._prefill_done = False
        self._phase = None
        self._token_mask = None

    def set_token_mask(self, mask):
        """Set an explicit [B, T, 1] float mask overriding scope for teacher-forced batched evaluation."""
        self._token_mask = mask

    def snapshot_gate_states(self):
        return {k: v.clone() for k, v in self._gate_states.items()}

    def restore_gate_states(self, snap):
        self._gate_states = {k: v.clone() for k, v in (snap or {}).items()}
        self._gate_values.clear()

    def set_phase(self, phase):
        """Explicitly set phase for chunked prefill engines: 'prefix' | 'final_prompt' | 'decode' | None."""
        if phase not in (None, "prefix", "final_prompt", "decode"):
            raise ValueError(f"invalid phase {phase!r}")
        self._phase = phase
        if phase == "decode":
            self._prefill_done = True

    def mark_prefill_complete(self):
        self._prefill_done = True

    def _scope_mask(self, B, T, device, dtype):
        """Returns None if all positions are active, False if none, or [1/B, T, 1] mask."""
        if self._token_mask is not None and self._token_mask.shape[1] == T:
            return self._token_mask.to(device=device, dtype=dtype)
        if self.scope == "all":
            return None
        if self._phase == "prefix":
            return False
        if self._phase == "final_prompt":
            if self.scope == "decode":
                return False
            m = torch.zeros((1, T, 1), device=device, dtype=dtype)
            m[:, -1:, :] = 1.0
            return m
        if self._phase == "decode":
            return None
        if T == 1:
            if self.scope == "decode" and not self._prefill_done:
                return False
            return None
        if self.scope == "decode":
            return False
        m = torch.zeros((1, T, 1), device=device, dtype=dtype)
        m[:, -1:, :] = 1.0
        return m

    def _active_gate(self, B, T, device, dtype):
        """Combined gate scalar [B, T, 1] from all gates observed so far (or carried state if gate layer > push layer)."""
        if not self.gates:
            return None
        parts = []
        for idx in range(len(self.gates)):
            if idx in self._gate_values and self._gate_values[idx].shape == (B, T):
                parts.append(self._gate_values[idx].to(device=device, dtype=dtype))
            elif idx in self._gate_states:
                parts.append(self._gate_states[idx].to(device=device, dtype=dtype)[:, None].expand(B, T))
            else:
                parts.append(torch.zeros((B, T), device=device, dtype=dtype))
        stacked = torch.stack(parts, dim=0)  # [G, B, T]
        if self.gate_combine == "max":
            g = stacked.max(dim=0).values
        elif self.gate_combine == "min":
            g = stacked.min(dim=0).values
        else:
            g = stacked.mean(dim=0)
        return g.unsqueeze(-1)  # [B, T, 1]

    def _col(self, mod, layer, n):
        key = (layer, n)
        c = self.cols.get(key)
        if c is None:
            c = decode_down_col(mod, n)
            self.cols[key] = c
        return c

    def pre_hook(self, layer, mod, h):
        """Called at down_proj pre-hook with h [B, T, inter]. Returns modified h or None."""
        B, T = h.shape[0], h.shape[1]
        # 1. Update any conditional gates attached to this layer (always read unsteered raw activation).
        if layer in self.gate_by_layer:
            for idx, g in self.gate_by_layer[layer]:
                raw = h[:, :, g.n].float()
                signed = raw if g.sign == "+" else -raw
                if g.width > 0.0:
                    inst = torch.sigmoid((signed - g.threshold) / g.width)
                else:
                    inst = (signed >= g.threshold).float()
                env, st = causal_decay_envelope(inst, g.decay, self._gate_states.get(idx))
                self._gate_values[idx] = env
                self._gate_states[idx] = st

        # 2. If steering at output site, only stash activations needed by mul/clamp modes; never mutate h.
        if self.site == "output":
            needed = self.need_pre_neurons.get(layer)
            if needed:
                for n in needed:
                    self._pre_acts[(layer, n)] = h[:, :, n].float()
            return None

        # 3. Legacy input-site steering (mutates h before down_proj).
        mine = self.by_layer.get(layer)
        if not mine:
            return None
        smask = self._scope_mask(B, T, h.device, torch.float32)
        if smask is False:
            return None
        gmask = self._active_gate(B, T, h.device, torch.float32)
        h_out = h.clone()
        for n, mode, vals in mine:
            v = vals.to(device=h.device, dtype=torch.float32)
            if n is None:
                # whole-layer mul
                scale = v[:, None, None]
                eff = 1.0 + (scale - 1.0) * (1.0 if smask is None else smask) * (1.0 if gmask is None else gmask)
                h_out = (h_out.float() * eff).to(h.dtype)
                continue
            cur = h_out[:, :, n].float()
            if mode == "mul":
                d_act = (v[:, None] - 1.0) * cur
            elif mode == "clamp":
                d_act = _clamp_delta(cur, v[:, None])
            else:
                d_act = v[:, None].expand(B, T)
            if smask is not None:
                d_act = d_act * smask[:, :, 0]
            if gmask is not None:
                d_act = d_act * gmask[:, :, 0]
            h_out[:, :, n] = (cur + d_act).to(h.dtype)
        return h_out

    def out_hook(self, layer, mod, out):
        """Called at down_proj forward hook with out [B, T, hidden]. Returns modified out or None."""
        if self.site != "output":
            return None
        mine = self.by_layer.get(layer)
        if not mine:
            return None
        B, T, H = out.shape
        smask = self._scope_mask(B, T, out.device, torch.float32)
        if smask is False:
            self._last_delta.pop(layer, None)
            # Clear stashed pre-acts for this layer
            for n in self.need_pre_neurons.get(layer, ()):
                self._pre_acts.pop((layer, n), None)
            return None
        gmask = self._active_gate(B, T, out.device, torch.float32)

        delta = torch.zeros((B, T, H), device=out.device, dtype=torch.float32)
        out_f = out.float()
        has_whole = False
        for n, mode, vals in mine:
            v = vals.to(device=out.device, dtype=torch.float32)
            if n is None:
                # Whole-layer MLP scaling (down_proj has no bias on Qwen3.5/3.8)
                has_whole = True
                d_whole = (v[:, None, None] - 1.0) * out_f
                if smask is not None:
                    d_whole = d_whole * smask
                if gmask is not None:
                    d_whole = d_whole * gmask
                delta = delta + d_whole
                continue
            col = self._col(mod, layer, n).to(device=out.device, dtype=torch.float32)
            if mode == "add":
                d_act = v[:, None].expand(B, T)
            elif mode == "mul":
                act = self._pre_acts.get((layer, n))
                if act is None:
                    raise RuntimeError(f"missing pre-activation for mul steering at L{layer} N{n}")
                d_act = (v[:, None] - 1.0) * act
            else:  # clamp
                act = self._pre_acts.get((layer, n))
                if act is None:
                    raise RuntimeError(f"missing pre-activation for clamp steering at L{layer} N{n}")
                d_act = _clamp_delta(act, v[:, None])
            if smask is not None:
                d_act = d_act * smask[:, :, 0]
            if gmask is not None:
                d_act = d_act * gmask[:, :, 0]
            delta = delta + d_act.unsqueeze(-1) * col.view(1, 1, H)

        for n in self.need_pre_neurons.get(layer, ()):
            self._pre_acts.pop((layer, n), None)

        if self.norm_preserve and not has_whole:
            self._last_delta[layer] = delta
        elif self.norm_preserve:
            self._last_delta[layer] = delta
        return (out_f + delta).to(out.dtype)

    def resid_hook(self, layer, out):
        """Called at DecoderLayer forward hook to apply exact residual norm preservation when enabled."""
        if not self.norm_preserve:
            return None
        delta = self._last_delta.pop(layer, None)
        if delta is None:
            return None
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        h_f = h.float()
        # Only touch tokens where delta is nonzero -> exact bit-for-bit preservation on baseline/unsteered rows.
        active = (delta != 0).any(dim=-1, keepdim=True)
        if not active.any():
            return None
        orig = h_f - delta
        orig_norm = orig.norm(dim=-1, keepdim=True)
        new_norm = h_f.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scaled = h_f * (orig_norm / new_norm)
        res = torch.where(active, scaled, h_f).to(h.dtype)
        return (res, *out[1:]) if is_tuple else res

    def step_finished(self):
        """Notify controller that a forward pass finished (marks prefill done for scope='decode'/'gen')."""
        self._prefill_done = True
        self._gate_values.clear()
        self._last_delta.clear()


def _clamp_delta(act, val):
    """One-sided activation clamping toward zero / suppressing excess activation without moving inactive tokens.

    - val < 0: suppresses positive activation (clamps positive excess down by at most |val|; 0 when act <= 0).
    - val > 0: suppresses negative activation (clamps negative excess up by at most val; 0 when act >= 0).
    - val == 0: exact no-op.
    """
    neg_mask = val < 0
    pos_mask = val > 0
    suppress_pos = -torch.minimum(act.clamp(min=0.0), (-val).clamp(min=0.0))
    suppress_neg = torch.minimum((-act).clamp(min=0.0), val.clamp(min=0.0))
    return torch.where(neg_mask, suppress_pos, torch.where(pos_mask, suppress_neg, torch.zeros_like(act)))


# ---------------------------------------------------------------- coherence & repetition diagnostics

_LOOP_SHORT = re.compile(r"(.{1,80}?)\1{11,}$", re.S)
_LOOP_MEDIUM = re.compile(r"(.{40,320}?)\1{3,}$", re.S)


def detect_repetition_loop(text, window=3000, min_chars=400):
    """Detect degenerate trailing repetition (both short token loops like `_and_salt` and medium 1-3 line
    paragraph loops), while ignoring indentation/whitespace runs and normal code structure."""
    tail = text[-window:]
    m = _LOOP_SHORT.search(tail)
    if m and len(m.group(0)) >= min_chars and len(m.group(1).strip()) >= 3:
        return True
    m2 = _LOOP_MEDIUM.search(tail)
    if m2 and len(m2.group(0)) >= min_chars and len(m2.group(1).strip()) >= 20:
        return True
    return False


def distinct_ngram_ratio(text, n=4):
    """Distinct word n-gram ratio in [0, 1]; 1.0 = no repeated n-grams, low values indicate looping."""
    words = text.split()
    if len(words) < n:
        return 1.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams)
