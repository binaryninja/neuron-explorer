"""Mixed-precision MoE loader foundation for M0-Runtime (Spec 03 §4.1/§4.2, issue #27).

Pure PyTorch, safetensors only, ``trust_remote_code=False`` on every loader call.
Numerical parity is prioritised over throughput: when native
``transformers>=5.24.0`` kernels are unavailable, expert layers run through
:class:`PackedExperts`, which keeps the stacked ``[E, ...]`` tensors packed and
dequantizes only the active top-k expert slices to FP32 per call. The same path is
the FP32 active-expert reference for the M0 (#28) dequantization cross-check.

Packing contract, verified in M0 against the pinned real shards
(``Blackfrost-AI/Inkling-2-Mini-Derisked`` @ ``c352150a`` and
``Blackfrost-Research/Zero-Cool-Mini`` @ ``0cf85ede``: safetensors headers,
``hf_quant_config.json``) and against ``transformers==5.26.0``
(``core_model_loading.Inkling2LoopDequantizeExperts``, ``conversion_mapping``):

* Keys live under ``model.llm.layers.<L>.mlp.experts.`` (``model.llm.embed`` /
  ``model.llm.unembed`` / ``model.visual`` for the other roles; ``mtp.safetensors``
  is a separate file).
* NVFP4, layers 0-19, block 16 along the last axis: ``w13_weight`` ``U8
  [E, 2I, d/2]`` / ``w2_weight`` ``U8 [E, d, I/2]`` hold two E2M1 codes per byte
  (low nibble = even index, code 8-15 = negative), ``<w>_scale`` is ``F8_E4M3
  [E, rows, cols/16]``, and the outer per-expert scale is ``<w>_amax`` (``F32 [E]``)
  ``/ <w>_outer_scale_denominator`` (``F32 [1]``).
* MXFP8, layers 20-23, block 32 along the last axis: ``F8_E4M3`` elements and
  ``<w>_scale`` ``U8 [E, rows, cols/32]`` E8M0 exponents (``2 ** (e - 127)``).
* ``w13`` rows are stored pair-interleaved (row ``2i`` = gate ``i``, row ``2i+1`` =
  up ``i``): upstream de-interleaves them into ``gate_up_proj = [gate; up]``. Wave 1
  assumed the chunked ``[gate; up]`` order, which stays the default for synthetic
  fixtures; real checkpoints need ``w13_layout="interleaved"``
  (:func:`load_inkling2_experts` sets it).
* The expert nonlinearity is the softcapped SwiGLU
  ``softcap_g(gate) * sigmoid(gate) * softcap_u(up)`` (``mlp_gate_softcap`` /
  ``mlp_up_softcap``), not ``silu(gate) * up``.
* ``hf_quant_config.json`` requires expert-input activation quantization: NVFP4
  with per-token ``amax`` and the Four-Over-Six ``fouroversix_mae`` block-scale rule
  (layers 0-19), MXFP8 block 32 with ``ue8m0`` scales (layers 20-23). It is simulated
  blockwise here; ``transformers==5.26.0`` itself dequantizes the experts to BF16 on
  load and applies no activation quantization.
* The natively loaded BF16 experts are NOT the BF16 rounding of the exact decode for
  most NVFP4 experts: without a quantizer the ``transformers==5.26.0`` loader casts
  every source tensor, including the FP32 per-expert ``<w>_amax``, to the parameter
  dtype before ``Inkling2LoopDequantizeExperts`` runs. Measured on an H100 (M0, both
  checkpoints): 926 / 3072 ``w13`` and 932 / 3072 ``w2`` expert slices are bit-equal
  to :meth:`PackedExperts.dequantize` (all 512 MXFP8 slices; 414 resp. 420 of the 2560
  NVFP4 ones); rounding ``amax`` to BF16 first reproduces the native weights. The
  exact FP32 decode here stays the reference; the op itself, fed FP32 ``amax``, is
  bit-equal to it on every sampled expert. :func:`repair_native_expert_weights`
  overwrites a natively loaded model's expert banks with the exact decode (FP32
  ``amax``, FP32 multiply, one final cast) and, run again with ``apply=False``, re-reads
  the checkpoint to verify it (3,072 / 3,072 slices of both tensors on both pinned
  checkpoints, H100, 2026-12-07).
* BF16 arithmetic is not reproducible across call shapes on this architecture. On an
  H100 a 1-token cached decode step and the same position inside a full uncached pass
  start from bit-identical embeddings; GPU kernels then return last-bit-different
  FP32 results for the two shapes (attention-residual products, FP32 linears, norm
  reductions, router logits) and the occasional one-step-different BF16 result (BF16
  linears), every ``.to(bfloat16)`` turns such a difference into a whole BF16 step, and
  top-8 routing turns those into different expert sets (about 20 % of the routing
  decisions of a 64-token continuation). The two passes end 0.1-14 logits apart on the
  top-20 tokens, which decides near-ties differently. The short convolutions, the
  expert loop and the relative-position bias are shape-invariant; TF32, cuDNN and
  ``torch.use_deterministic_algorithms`` change nothing; the model class only supports
  eager attention. :func:`enable_high_precision_compute` runs the same stored weights
  in FP32 (expert banks stay BF16 in memory, active experts are widened per call): the
  cached and uncached logits then agree to about 1e-4 with no routing difference.
* ``safe_open(...).get_tensor`` hands out views of a whole-file ``mmap``; the real
  checkpoints are one 19.5 GB shard, so :func:`read_tensors` copies tensors out of
  the mapping (one live mapping per retained tensor exhausts the address-space cap of
  a cluster container).
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .diff_engine import checkpoint_index
from .schemas import UnsafeArtifactError, assert_safe_loader_kwargs, assert_safe_pickle_policy

GIB = float(1 << 30)
E2M1_MAX, E4M3_MAX = 6.0, 448.0
NVFP4_OUTER_DENOMINATOR = E2M1_MAX * E4M3_MAX
_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NATIVE_MIN_TRANSFORMERS = (5, 24, 0)
VRAM_GIB = {"rtx5090": 32.0, "h100": 80.0, "h200": 141.0}
MIN_HEADROOM_GIB = {"overlay_path_a": 4.0, "sequential_path_b": 5.0}
MIN_MEM_AVAILABLE_GIB = 12.0


class NativeLoaderUnavailable(RuntimeError):
    """Native quantized kernels are missing; use the :class:`PackedExperts` fallback."""


@dataclass(frozen=True)
class QuantSpec:
    scheme: str  # "nvfp4" | "mxfp8" | "none"
    block: int


NVFP4 = QuantSpec("nvfp4", 16)
MXFP8 = QuantSpec("mxfp8", 32)
UNQUANTIZED = QuantSpec("none", 1)


# ------------------------------------------------------------------ element formats
def _e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round to E4M3 (saturating at +-448) and return FP32."""
    return x.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


def _e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round to the E2M1 lattice {0, .5, 1, 1.5, 2, 3, 4, 6} (ties to even, saturating)."""
    a = x.float().abs().clamp(max=E2M1_MAX)
    q = torch.where(a < 2, torch.round(a * 2) / 2, torch.where(a < 4, torch.round(a), torch.round(a / 2) * 2))
    return torch.copysign(q, x.float())


def _blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    if x.shape[-1] % block:
        raise ValueError(f"Last dimension {x.shape[-1]} is not a multiple of block {block}")
    return x.reshape(*x.shape[:-1], x.shape[-1] // block, block)


def _per_expert(value: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcast a scalar / per-expert tensor over ``like`` ([E, ...] or [...])."""
    value = value.float()
    if value.numel() == 1:
        return value.reshape(())
    return value.reshape(value.shape[0], *([1] * (like.ndim - 1)))


def _mx_scale(scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.uint8:  # E8M0 shared exponent
        return torch.exp2(scale.float() - 127.0)
    return scale.float()


# ----------------------------------------------------------------------- weights
def dequantize_nvfp4(packed, scale, amax, outer_scale_denominator, *, block: int = 16) -> torch.Tensor:
    """Exact FP32 decode of packed NVFP4 weights ``[..., out, in / 2]`` -> ``[..., out, in]``."""
    if packed.dtype != torch.uint8:
        raise ValueError("NVFP4 weights must be packed uint8")
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    lut = torch.tensor(_E2M1_LUT + tuple(-v for v in _E2M1_LUT), device=packed.device)
    values = lut[nibbles]
    steps = scale.float().repeat_interleave(block, dim=-1)
    if steps.shape != values.shape:
        raise ValueError(f"NVFP4 scale {tuple(scale.shape)} does not cover {tuple(values.shape)} at block {block}")
    outer = _per_expert(amax, values) / _per_expert(outer_scale_denominator, values)
    return values * steps * outer


def dequantize_mxfp8(codes, scale, *, block: int = 32) -> torch.Tensor:
    """Exact FP32 decode of MXFP8 weights (E4M3 elements, per-block shared scale)."""
    if codes.dtype == torch.uint8:
        codes = codes.view(torch.float8_e4m3fn)
    if codes.dtype != torch.float8_e4m3fn:
        raise ValueError("MXFP8 weights must be E4M3 (float8_e4m3fn or its uint8 bytes)")
    steps = _mx_scale(scale).repeat_interleave(block, dim=-1)
    if steps.shape != codes.shape:
        raise ValueError(f"MXFP8 scale {tuple(scale.shape)} does not cover {tuple(codes.shape)} at block {block}")
    return codes.float() * steps


def quantize_nvfp4(weight, *, block: int = 16, denominator: float = NVFP4_OUTER_DENOMINATOR) -> dict:
    """Reference NVFP4 encoder (fixtures / parity cross-checks); per-expert outer scale."""
    w = weight.float()
    amax = w.abs().amax(dim=(-2, -1)).clamp_min(torch.finfo(torch.float32).tiny)
    outer = (amax / denominator).reshape(*amax.shape, 1, 1)
    grouped = _blocks(w, block)
    scale = _e4m3(grouped.abs().amax(-1) / E2M1_MAX / outer)
    step = (scale * outer).unsqueeze(-1)
    q = _e2m1(torch.where(step > 0, grouped / step, torch.zeros_like(grouped))).flatten(-2)
    magnitude = torch.tensor(_E2M1_LUT, device=w.device)
    # the sign bit is stored even for zero codes (real shards hold code 8 = -0.0)
    code = (q.abs().unsqueeze(-1) == magnitude).float().argmax(-1) + 8 * torch.signbit(q)
    pairs = code.reshape(*code.shape[:-1], -1, 2).to(torch.uint8)
    return dict(
        weight=pairs[..., 0] | (pairs[..., 1] << 4), scale=scale.to(torch.float8_e4m3fn),
        amax=amax, outer_scale_denominator=torch.tensor(float(denominator)),
    )


def _mx_exponent(peak: torch.Tensor) -> torch.Tensor:
    """Smallest power-of-two block exponent whose E4M3 range (+-448) holds ``peak`` unsaturated.

    ``ceil(log2(peak / 448))`` reproduces the stored E8M0 scales of the real MXFP8
    layers exactly (block maxima land in ``(224, 448]`` steps).
    """
    exponent = torch.ceil(torch.log2(peak.clamp_min(torch.finfo(torch.float32).tiny) / E4M3_MAX))
    # guard the float log at exact powers of two
    exponent = torch.where(peak > E4M3_MAX * torch.exp2(exponent), exponent + 1, exponent)
    exponent = torch.where(peak <= E4M3_MAX * torch.exp2(exponent - 1), exponent - 1, exponent)
    return exponent.clamp(-127, 127)


def quantize_mxfp8(weight, *, block: int = 32) -> dict:
    """Reference MXFP8 encoder: power-of-two block scale so the block max fits E4M3."""
    grouped = _blocks(weight.float(), block)
    exponent = _mx_exponent(grouped.abs().amax(-1))
    codes = _e4m3(grouped / torch.exp2(exponent).unsqueeze(-1)).flatten(-2)
    return dict(weight=codes.to(torch.float8_e4m3fn), scale=(exponent + 127).to(torch.uint8))


# -------------------------------------------------------------------- activations
NVFP4_SCALE_RULES = ("static_6", "fouroversix_mae", "fouroversix_mse")
MX_SCALE_RULES = ("floor_log2", "unsaturated")


def fake_quant_activation(x, spec: QuantSpec, *, amax=None, scale_rule: str = "static_6",
                          denominator: float = NVFP4_OUTER_DENOMINATOR,
                          mx_scale_rule: str = "floor_log2") -> torch.Tensor:
    """Simulated blockwise activation quantization along the last axis, in FP32.

    NVFP4: outer scale ``amax / denominator`` (calibrated ``amax`` if given, else the
    per-row / per-token dynamic max), per-block E4M3 scale, E2M1 elements clipped at
    +-6 steps. ``scale_rule="static_6"`` maps every block maximum to 6;
    ``"fouroversix_mae"`` / ``"fouroversix_mse"`` (Four Over Six, the rule the real
    ``hf_quant_config.json`` declares for expert inputs) quantizes each block with its
    maximum mapped to 6 and to 4 and keeps the candidate with the lower mean
    absolute / squared error (ties keep 6).
    MXFP8: per-block power-of-two scale and E4M3 elements. ``mx_scale_rule="floor_log2"``
    (Wave 1 default) uses ``2 ** (floor(log2(peak)) - 8)`` and saturates at +-448
    steps; ``"unsaturated"`` uses the ``ceil(log2(peak / 448))`` exponent that the
    real MXFP8 weight shards are encoded with.
    """
    if scale_rule not in NVFP4_SCALE_RULES:
        raise ValueError(f"scale_rule must be one of {NVFP4_SCALE_RULES}")
    if mx_scale_rule not in MX_SCALE_RULES:
        raise ValueError(f"mx_scale_rule must be one of {MX_SCALE_RULES}")
    if spec.scheme == "none":
        return x.float()
    grouped = _blocks(x.float(), spec.block)
    peak = grouped.abs().amax(-1, keepdim=True)
    tiny = torch.finfo(torch.float32).tiny
    if spec.scheme == "mxfp8":
        if mx_scale_rule == "unsaturated":
            step = torch.exp2(_mx_exponent(peak))
        else:
            step = torch.exp2(torch.floor(torch.log2(peak.clamp_min(tiny))) - 8)
        return (_e4m3(grouped / step) * step).reshape(x.shape)
    if spec.scheme != "nvfp4":
        raise ValueError(f"Unknown quantization scheme {spec.scheme!r}")
    if amax is None:
        top = x.float().abs().amax(-1, keepdim=True)
    else:
        top = torch.as_tensor(amax, dtype=torch.float32, device=x.device).expand(*x.shape[:-1], 1)
    outer = (top / float(denominator)).clamp_min(tiny).unsqueeze(-1)

    def quantized(block_max: float) -> torch.Tensor:
        step = _e4m3(peak / block_max / outer) * outer
        q = _e2m1(torch.where(step > 0, grouped / step.clamp_min(tiny), torch.zeros_like(grouped)))
        return q * step

    out = quantized(E2M1_MAX)
    if scale_rule != "static_6":
        alt = quantized(4.0)
        power = 1 if scale_rule == "fouroversix_mae" else 2
        err_six = (out - grouped).abs().pow(power).sum(-1, keepdim=True)
        err_four = (alt - grouped).abs().pow(power).sum(-1, keepdim=True)
        out = torch.where(err_four < err_six, alt, out)
    return out.reshape(x.shape)


def softcapped_swiglu(gate_softcap: float, up_softcap: float) -> Callable:
    """Real Inkling2 expert nonlinearity: ``softcap_g(gate) * sigmoid(gate) * softcap_u(up)``.

    ``softcap_c(v) = tanh(v / c) * c``; the sigmoid sees the raw gate. Matches
    ``Inkling2LoopSoftcappedSwiGLU`` in ``transformers==5.26.0``.
    """
    gate_cap, up_cap = float(gate_softcap), float(up_softcap)

    def combine(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gate, up = gate.float(), up.float()
        return torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * torch.tanh(up / up_cap) * up_cap

    return combine


# ------------------------------------------------------------------------ experts
def infer_quant_spec(tensors: dict[str, Any], name: str) -> QuantSpec:
    """Per-layer scheme from the stored tensors (heterogeneous checkpoints mix both)."""
    weight = tensors[name]
    if f"{name}_amax" in tensors and f"{name}_outer_scale_denominator" in tensors:
        return NVFP4
    if f"{name}_scale" in tensors and weight.dtype in (torch.float8_e4m3fn, torch.uint8):
        return MXFP8
    if weight.is_floating_point() and weight.dtype != torch.float8_e4m3fn:
        return UNQUANTIZED
    raise ValueError(f"Cannot infer quantization scheme for {name}")


@dataclass
class PackedExperts:
    """One layer's stacked experts, kept packed; active slices decode to FP32 on demand.

    ``tensors`` holds ``w13_weight`` / ``w2_weight`` plus their ``_scale`` /
    ``_amax`` / ``_outer_scale_denominator`` companions. ``w13`` is the fused
    gate/up projection: ``w13_layout="chunked"`` stores ``[gate; up]`` (synthetic
    fixtures), ``"interleaved"`` stores row ``2i`` = gate ``i`` and row ``2i+1`` =
    up ``i`` (real Inkling2 checkpoints); ``gate_first`` selects which of the two
    comes first. An expert computes ``w2(combine(gate(x), up(x)))`` where
    ``combine`` defaults to ``act(gate) * up`` (real checkpoints:
    :func:`softcapped_swiglu`). ``input_amax`` optionally supplies calibrated
    activation ceilings per linear (``{"w13_weight": .., "w2_weight": ..}``) and
    ``activation_scale_rule`` / ``mx_activation_rule`` pick the NVFP4 / MXFP8
    block-scale rule for simulated expert-input quantization.
    """

    tensors: dict[str, torch.Tensor]
    gate_first: bool = True
    input_amax: dict[str, float] = field(default_factory=dict)
    quantized_inputs: tuple[str, ...] = ("w13_weight", "w2_weight")
    w13_layout: str = "chunked"
    combine: Callable | None = None
    activation_scale_rule: str = "static_6"
    mx_activation_rule: str = "floor_log2"

    def __post_init__(self):
        if self.w13_layout not in ("chunked", "interleaved"):
            raise ValueError("w13_layout must be 'chunked' or 'interleaved'")

    def spec(self, name: str = "w13_weight") -> QuantSpec:
        return infer_quant_spec(self.tensors, name)

    @property
    def num_experts(self) -> int:
        return self.tensors["w13_weight"].shape[0]

    def dequantize(self, name: str, expert_ids=None) -> torch.Tensor:
        """FP32 ``[k, out, in]`` for ``expert_ids`` (all experts when ``None``)."""
        t, spec = self.tensors, self.spec(name)
        idx = slice(None) if expert_ids is None else torch.as_tensor(expert_ids, device=t[name].device)

        def pick(key):
            value = t[key]
            return value if value.numel() == 1 else value[idx]

        if spec.scheme == "nvfp4":
            return dequantize_nvfp4(t[name][idx], t[f"{name}_scale"][idx], pick(f"{name}_amax"),
                                    pick(f"{name}_outer_scale_denominator"), block=spec.block)
        if spec.scheme == "mxfp8":
            return dequantize_mxfp8(t[name][idx], t[f"{name}_scale"][idx], block=spec.block)
        return t[name][idx].float()

    def split_gate_up(self, fused: torch.Tensor, dim: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
        """Split a fused ``w13`` axis (weight rows or their outputs) into ``(gate, up)``."""
        if self.w13_layout == "interleaved":
            pairs = fused.unflatten(dim, (fused.shape[dim] // 2, 2))
            first, second = pairs.unbind(dim if dim >= 0 else dim + pairs.ndim)
        else:
            first, second = fused.chunk(2, dim=dim)
        return (first, second) if self.gate_first else (second, first)

    def gate_up_proj(self, expert_ids=None) -> torch.Tensor:
        """FP32 ``[k, 2I, d]`` in the upstream ``[gate; up]`` row order (``gate_up_proj``)."""
        gate, up = self.split_gate_up(self.dequantize("w13_weight", expert_ids), dim=-2)
        return torch.cat((gate, up), dim=-2)

    def _input(self, x, name, quantize):
        if not quantize or name not in self.quantized_inputs:
            return x
        spec = self.spec(name)
        kwargs = {}
        if spec.scheme == "nvfp4":
            kwargs["scale_rule"] = self.activation_scale_rule
        elif spec.scheme == "mxfp8":
            kwargs["mx_scale_rule"] = self.mx_activation_rule
        return fake_quant_activation(x, spec, amax=self.input_amax.get(name), **kwargs)

    def forward_active(self, x, topk_ids, topk_weights, *, act: Callable = F.silu,
                       quantize_inputs: bool = True) -> torch.Tensor:
        """Exact FP32 MoE output for tokens ``x [T, d]`` routed to ``topk_ids [T, k]``.

        Only experts present in ``topk_ids`` are dequantized, one at a time.
        """
        x = x.float()
        w2_out = self.tensors["w2_weight"].shape[-2]
        out = torch.zeros(x.shape[0], w2_out, dtype=torch.float32, device=x.device)
        for expert in torch.unique(topk_ids).tolist():
            rows, slots = (topk_ids == expert).nonzero(as_tuple=True)
            w13 = self.dequantize("w13_weight", [expert])[0]
            w2 = self.dequantize("w2_weight", [expert])[0]
            gate, up = self.split_gate_up(self._input(x[rows], "w13_weight", quantize_inputs) @ w13.T)
            mixed = act(gate) * up if self.combine is None else self.combine(gate, up)
            hidden = self._input(mixed, "w2_weight", quantize_inputs)
            out.index_add_(0, rows, (hidden @ w2.T) * topk_weights[rows, slots].float().unsqueeze(-1))
        return out


def read_tensors(checkpoint_dir, keys, *, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Read named tensors from a safetensors checkpoint (never pickle).

    Each shard is opened once and every tensor is copied out of the mapping.
    ``safe_open(...).get_tensor`` returns views into a whole-file ``mmap``: on the
    real single-shard checkpoints (19.5 GB) one open per key kept one 19.5 GB
    mapping alive per returned tensor, and loading a second expert layer failed
    with ``unable to mmap ... Cannot allocate memory`` inside a cluster container.
    """
    index = checkpoint_index(checkpoint_dir)
    by_shard: dict[Any, list[str]] = {}
    for key in keys:
        by_shard.setdefault(index[key], []).append(key)
    loaded = {}
    for path, names in by_shard.items():
        assert_safe_pickle_policy(path)
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in names:
                tensor = shard.get_tensor(key)
                moved = tensor.to(device)
                loaded[key] = moved.clone() if moved is tensor else moved  # never keep the mapping alive
                del tensor, moved
    return {key: loaded[key] for key in keys}


def load_packed_experts(checkpoint_dir, layer_prefix: str, *, device: str = "cpu", **kwargs) -> PackedExperts:
    """Load ``<layer_prefix>experts.{w13,w2}_weight*`` packed, e.g. ``layers.7.mlp.``."""
    prefix = f"{layer_prefix}experts."
    keys = [k for k in checkpoint_index(checkpoint_dir) if k.startswith(prefix)]
    if not keys:
        raise KeyError(f"No expert tensors under {prefix!r}")
    loaded = read_tensors(checkpoint_dir, keys, device=device)
    return PackedExperts({k[len(prefix):]: v for k, v in loaded.items()}, **kwargs)


INKLING2_LAYER_PREFIX = "model.llm.layers.{layer}.mlp."


def inkling2_expert_kwargs(config: dict | None = None, quant_config: dict | None = None) -> dict:
    """:class:`PackedExperts` conventions of real Inkling2 checkpoints.

    ``config`` is the parsed ``config.json`` (softcaps under ``text_config``) and
    ``quant_config`` the parsed ``hf_quant_config.json`` (NVFP4 activation
    ``scale_selection_rule``); both are plain data, never executed.
    """
    text = (config or {}).get("text_config") or config or {}
    rule = "static_6"
    for group in ((quant_config or {}).get("model") or {}).get("parameter_groups", []):
        act = group.get("required_activation_quantization") or {}
        if group.get("compute_dtype") == "nvfp4" and act.get("scale_selection_rule") in NVFP4_SCALE_RULES:
            rule = act["scale_selection_rule"]
    return dict(
        w13_layout="interleaved", gate_first=True, activation_scale_rule=rule, mx_activation_rule="unsaturated",
        combine=softcapped_swiglu(text.get("mlp_gate_softcap", 4.0), text.get("mlp_up_softcap", 25.0)),
    )


def load_inkling2_experts(checkpoint_dir, layer: int, *, device: str = "cpu", config: dict | None = None,
                          quant_config: dict | None = None, **kwargs) -> PackedExperts:
    """Load one real Inkling2 layer's packed experts with the verified conventions."""
    root = Path(checkpoint_dir)

    def read_json(name):
        path = root / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    config = read_json("config.json") if config is None else config
    quant_config = read_json("hf_quant_config.json") if quant_config is None else quant_config
    options = inkling2_expert_kwargs(config, quant_config) | kwargs
    return load_packed_experts(root, INKLING2_LAYER_PREFIX.format(layer=int(layer)), device=device, **options)


# ------------------------------------------- native expert-weight repair (M0 bug #1)
EXPERT_MODULE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")


def expert_modules(model) -> list[tuple[int, str, Any]]:
    """``(physical_layer, module_name, module)`` of every text expert bank, by layer."""
    found = []
    for name, module in model.named_modules():
        match = EXPERT_MODULE_RE.search(name)
        if match and "vision" not in name and "visual" not in name:
            found.append((int(match.group(1)), name, module))
    return sorted(found, key=lambda item: item[0])


def with_amax_cast(packed: PackedExperts, dtype) -> PackedExperts:
    """``packed`` with every per-expert NVFP4 ``amax`` rounded to ``dtype`` first.

    This is what the ``transformers==5.26.0`` loader does before
    ``Inkling2LoopDequantizeExperts`` runs (it casts every source tensor to the parameter
    dtype). It is only used to *explain* a natively loaded weight, never to compute one.
    """
    return dataclasses.replace(packed, tensors={
        key: value.to(dtype).float() if key.endswith("_amax") else value for key, value in packed.tensors.items()})


def exact_expert_weights(packed: PackedExperts, expert_ids, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """``(gate_up_proj, down_proj)`` slices for ``expert_ids``: exact FP32 dequantization with the
    stored FP32 ``amax``; the cast to ``dtype`` happens only after the FP32 multiply."""
    return packed.gate_up_proj(expert_ids).to(dtype), packed.dequantize("w2_weight", expert_ids).to(dtype)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-slice (axis 0) bit equality of two same-dtype tensors (``-0.0 != 0.0``, NaN payloads count)."""
    width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return (a.contiguous().view(width) == b.contiguous().view(width)).flatten(1).all(1)


@torch.no_grad()
def repair_expert_module(module, packed: PackedExperts, *, chunk: int = 8, apply: bool = True) -> dict:
    """Compare one natively loaded expert bank with the exact dequantization and (``apply``) fix it in place.

    ``module`` holds ``gate_up_proj [E, 2I, d]`` / ``down_proj [E, d, I]`` in its own dtype.
    The report counts, per tensor, the expert slices that are bit-equal to the exact
    decode before the repair, the slices explained by the loader's ``amax`` cast, the
    largest error relative to the expert's largest weight, and (re-read from the
    parameters afterwards) the slices that are bit-equal after the repair.
    """
    dtype = module.gate_up_proj.dtype
    cast = with_amax_cast(packed, dtype)
    count = packed.num_experts
    if module.gate_up_proj.shape[0] != count or module.down_proj.shape[0] != count:
        raise ValueError(f"expert bank holds {module.gate_up_proj.shape[0]} experts, checkpoint {count}")
    stats = {f"{name}_{key}": 0 for name in ("w13", "w2")
             for key in ("bit_equal_before", "bit_equal_with_amax_cast_before", "bit_equal_after",
                         "elements_changed")}
    worst = {"w13": 0.0, "w2": 0.0}
    for start in range(0, count, chunk):
        ids = list(range(start, min(start + chunk, count)))
        fp32 = {"w13": packed.gate_up_proj(ids), "w2": packed.dequantize("w2_weight", ids)}
        explained = {"w13": cast.gate_up_proj(ids).to(dtype), "w2": cast.dequantize("w2_weight", ids).to(dtype)}
        for name, parameter in (("w13", module.gate_up_proj), ("w2", module.down_proj)):
            exact = fp32[name].to(dtype)  # cast only after the exact FP32 multiply
            native = parameter[ids]
            if native.shape != exact.shape:
                raise ValueError(f"{name}: native {tuple(native.shape)} vs exact {tuple(exact.shape)}")
            stats[f"{name}_bit_equal_before"] += int(_same_bits(exact, native).sum())
            stats[f"{name}_bit_equal_with_amax_cast_before"] += int(_same_bits(explained[name], native).sum())
            stats[f"{name}_elements_changed"] += int((exact != native).sum())
            peak = fp32[name].abs().flatten(1).amax(1).clamp_min(1e-30)
            worst[name] = max(worst[name], float(((native.float() - fp32[name]).abs().flatten(1).amax(1) / peak).max()))
            if apply:
                parameter.data[ids] = exact
            stats[f"{name}_bit_equal_after"] += int(_same_bits(exact, parameter[ids]).sum())
        del fp32, explained
    return dict(stats, scheme=packed.spec("w13_weight").scheme, num_experts=count, applied=bool(apply),
                native_dtype=str(dtype).replace("torch.", ""), w13_max_abs_error_over_expert_max=worst["w13"],
                w2_max_abs_error_over_expert_max=worst["w2"])


def summarize_expert_repair(layers: list[dict]) -> dict:
    """Totals over per-layer :func:`repair_expert_module` reports (overall and by scheme)."""
    def total(rows, key):
        return sum(int(row.get(key, 0)) for row in rows)

    keys = [f"{name}_{key}" for name in ("w13", "w2")
            for key in ("bit_equal_before", "bit_equal_with_amax_cast_before", "bit_equal_after", "elements_changed")]
    slices = total(layers, "num_experts")
    out: dict[str, Any] = {"expert_slices": slices, **{key: total(layers, key) for key in keys}}
    for name in ("w13", "w2"):
        out[f"{name}_max_abs_error_over_expert_max_before"] = max(
            (row.get(f"{name}_max_abs_error_over_expert_max", 0.0) for row in layers), default=0.0)
    out["all_bit_equal_before"] = bool(layers) and all(out[f"{n}_bit_equal_before"] == slices for n in ("w13", "w2"))
    out["all_bit_equal_after"] = bool(layers) and all(out[f"{n}_bit_equal_after"] == slices for n in ("w13", "w2"))
    out["by_scheme"] = {scheme: {"expert_slices": total(rows, "num_experts"), **{key: total(rows, key) for key in keys}}
                        for scheme in sorted({row["scheme"] for row in layers})
                        for rows in [[row for row in layers if row["scheme"] == scheme]]}
    return out


def repair_native_expert_weights(model, checkpoint_dir, *, apply: bool = True, device=None, chunk: int = 8,
                                 config: dict | None = None, quant_config: dict | None = None,
                                 load: Callable | None = None, log: Callable[[str], None] | None = None) -> dict:
    """Make every natively loaded expert bank equal to the exact FP32-``amax`` dequantization.

    ``transformers==5.26.0`` rounds the FP32 per-expert NVFP4 ``amax`` to the parameter
    dtype before dequantizing, which leaves most NVFP4 expert slices up to 0.6 % of
    their largest weight away from the stored value. This re-decodes each layer from the
    packed checkpoint tensors (FP32 ``amax``, FP32 multiply, one final cast) and writes
    the result over ``gate_up_proj`` / ``down_proj``. With ``apply=False`` nothing is
    written: the same pass, run again after a repair, is an independent re-read that
    verifies it (``all_bit_equal_before`` is then the post-repair state).

    ``load(layer) -> PackedExperts`` overrides the checkpoint reader (tests).
    """
    layers = []
    for layer, name, module in expert_modules(model):
        if getattr(module, "gate_up_proj", None) is None or getattr(module, "down_proj", None) is None:
            continue
        where = device if device is not None else module.gate_up_proj.device
        packed = load(layer) if load is not None else load_inkling2_experts(
            checkpoint_dir, layer, device=str(where), config=config, quant_config=quant_config)
        entry = dict(repair_expert_module(module, packed, chunk=chunk, apply=apply), layer=layer, module=name)
        layers.append(entry)
        if log is not None:
            log(f"expert weights layer {layer:2d} ({entry['scheme']}): bit-equal before w13 "
                f"{entry['w13_bit_equal_before']}/{entry['num_experts']} w2 {entry['w2_bit_equal_before']}"
                f"/{entry['num_experts']}; after w13 {entry['w13_bit_equal_after']} w2 {entry['w2_bit_equal_after']}")
        del packed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(summarize_expert_repair(layers), applied=bool(apply), layers=layers,
                rule="exact FP32 dequantization with the stored FP32 amax; cast to the parameter dtype last")


# ------------------------------------------------ cache parity (M0 bug #2) helpers
def backend_flags() -> dict:
    """The torch backend switches that change GPU kernel numerics."""
    return {
        "cuda.matmul.allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn.enabled": bool(torch.backends.cudnn.enabled),
        "cudnn.benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn.deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def set_strict_numerics(*, tf32: bool = False, cudnn_deterministic: bool = True,
                        deterministic_algorithms: bool = False) -> dict:
    """Pin the kernel-numerics switches for a replay and return ``{"before", "after"}``.

    TensorFloat-32 is switched off for matmul and for cuDNN convolutions (PyTorch leaves
    ``cudnn.allow_tf32`` on by default, so FP32 convolutions otherwise run with a 10-bit
    mantissa on Ampere and newer cards), cuDNN autotuning is off and its deterministic
    algorithms are on.
    """
    before = backend_flags()
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(cudnn_deterministic)
    if deterministic_algorithms:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return {"before": before, "after": backend_flags()}


def compute_dtype_of(name: str | torch.dtype | None):
    if name is None or isinstance(name, torch.dtype):
        return name
    table = {"native": None, "bf16": None, "bfloat16": None, "fp32": torch.float32, "float32": torch.float32,
             "fp64": torch.float64, "float64": torch.float64}
    if name not in table:
        raise ValueError(f"compute dtype must be one of {sorted(table)}")
    return table[name]


def expert_activation_quantizers(quant_config: dict | None) -> dict[int, Callable]:
    """Per physical layer, the simulated expert-input quantizer that ``hf_quant_config.json`` declares.

    Returns ``{layer: quantize(x, name)}`` with ``name`` in ``("w13_weight", "w2_weight")``:
    NVFP4 layers use a per-token dynamic ``amax`` and the declared block-scale rule,
    MXFP8 layers the unsaturated power-of-two block scale (the same simulation as
    :meth:`PackedExperts.forward_active`). ``quant_config`` is parsed as data.
    """
    rule = inkling2_expert_kwargs({}, quant_config)["activation_scale_rule"]
    out: dict[int, Callable] = {}
    for group in ((quant_config or {}).get("model") or {}).get("parameter_groups", []):
        scheme = group.get("compute_dtype")
        if scheme not in ("nvfp4", "mxfp8"):
            continue
        spec = NVFP4 if scheme == "nvfp4" else MXFP8
        kwargs = {"scale_rule": rule} if scheme == "nvfp4" else {"mx_scale_rule": "unsaturated"}

        def quantize(x, name, _spec=spec, _kwargs=kwargs):
            return fake_quant_activation(x, _spec, **_kwargs)

        for tensor in group.get("tensors", []):
            match = re.search(r"layers\.(\d+)\.mlp\.experts\.", tensor)
            if match:
                out[int(match.group(1))] = quantize
    return out


def high_precision_expert_forward(module, dtype=torch.float32, *, quantize: Callable | None = None) -> Callable:
    """Forward for a natively loaded expert bank that does its arithmetic in ``dtype``.

    Same algorithm as the upstream eager expert loop (ascending expert index, one
    ``index_add_`` per active expert), but the active experts' stored weights are
    widened to ``dtype`` and every product and sum stays in ``dtype``: no intermediate
    is rounded to BF16. Stored BF16 weights are exactly representable in FP32/FP64, so
    this evaluates the same weights with less rounding, and only active experts are
    widened (the bank itself stays in its storage dtype).

    ``quantize(x, name)`` (diagnostic, see :func:`expert_activation_quantizers`) is
    applied to the input of each of the two expert matmuls; the default applies none,
    like ``transformers`` itself.
    """
    def forward(hidden_states, top_k_index, top_k_weights):
        states = hidden_states.to(dtype)
        if quantize is not None:
            states = quantize(states, "w13_weight").to(dtype)
        out = torch.zeros_like(states)
        count = module.gate_up_proj.shape[0]
        for expert in torch.unique(top_k_index).tolist():
            if expert >= count:  # padding sentinel used by some routers
                continue
            rows, slots = (top_k_index == expert).nonzero(as_tuple=True)
            gate, up = F.linear(states[rows], module.gate_up_proj[expert].to(dtype)).chunk(2, dim=-1)
            mixed = module.act_fn(gate, up).to(dtype)
            if quantize is not None:
                mixed = quantize(mixed, "w2_weight").to(dtype)
            update = F.linear(mixed, module.down_proj[expert].to(dtype))
            out.index_add_(0, rows, update * top_k_weights[rows, slots, None].to(dtype))
        return out.to(hidden_states.dtype)

    return forward


def enable_expert_activation_quant(model, quant_config: dict | None, dtype=torch.float32) -> dict:
    """Diagnostic: add the simulated expert-input activation quantization to every expert bank.

    Replaces each bank's forward by :func:`high_precision_expert_forward` with the
    layer's quantizer from ``hf_quant_config.json``. The serving stack the published
    numbers come from applies this quantization; ``transformers`` does not, and neither
    does the pinned replay runtime.
    """
    quantizers = expert_activation_quantizers(quant_config)
    patched = []
    for layer, _, module in expert_modules(model):
        if layer in quantizers and getattr(module, "gate_up_proj", None) is not None:
            module.forward = high_precision_expert_forward(module, dtype, quantize=quantizers[layer])
            patched.append(layer)
    return {"layers_with_activation_quant": patched, "compute_dtype": str(dtype).replace("torch.", ""),
            "nvfp4_scale_rule": inkling2_expert_kwargs({}, quant_config)["activation_scale_rule"]}


def enable_high_precision_compute(model, dtype=torch.float32) -> dict:
    """Run a natively loaded Inkling2 model's arithmetic in ``dtype`` without widening the expert banks.

    Every floating-point parameter and buffer outside the expert banks is widened to
    ``dtype`` (the hidden-state dtype follows the embedding, so every ``.to(dtype)``
    round trip in the model class stops rounding to BF16) and each expert bank's forward
    is replaced by :func:`high_precision_expert_forward`. The stored values do not
    change: BF16 weights are exactly representable in FP32. Expert banks keep their
    storage dtype because widening all 3,072 experts would not fit an 80 GB card.

    Measured with ``torch.float32`` on the real checkpoints (H100): 786 tensors widened
    (7.1 GiB after widening), 52.8 GiB allocated, decode 4.6 tok/s. ``torch.float64``
    works on plain modules but not on ``transformers==5.26.0`` ``Inkling2Loop*``: its
    router casts its input to FP32 and then meets a float64 weight.
    """
    banks = {id(module): (layer, name, module) for layer, name, module in expert_modules(model)}
    skip = {id(parameter) for _, _, module in banks.values() for parameter in module.parameters(recurse=False)}
    widened = widened_bytes = 0
    for _, parameter in list(model.named_parameters()) + list(model.named_buffers()):
        if id(parameter) in skip or not parameter.is_floating_point() or parameter.dtype == dtype:
            continue
        if parameter.dtype.itemsize >= torch.empty((), dtype=dtype).element_size():
            continue  # never narrow (FP32-pinned modules stay FP32 under an FP32 request)
        parameter.data = parameter.data.to(dtype)
        widened += 1
        widened_bytes += parameter.numel() * parameter.element_size()
    for _, _, module in banks.values():
        module.forward = high_precision_expert_forward(module, dtype)
    return {"compute_dtype": str(dtype).replace("torch.", ""), "tensors_widened": widened,
            "widened_gib": widened_bytes / GIB, "expert_banks_patched": len(banks),
            "expert_storage_dtype": sorted({str(m.gate_up_proj.dtype).replace("torch.", "")
                                            for _, _, m in banks.values() if hasattr(m, "gate_up_proj")})}


def _output_cache(output):
    for name in ("cache", "past_key_values"):
        value = getattr(output, name, None)
        if value is not None:
            return name, value
    raise RuntimeError("model output carries no cache (use_cache=True was not honoured)")


def logit_gap_summary(uncached: torch.Tensor, cached: torch.Tensor, *, top_k: int = 20) -> dict:
    """Compare two ``[N, vocab]`` logit tables position by position (pure tensor math).

    Reports the largest absolute difference over the whole vocabulary and over the
    uncached top-``top_k`` tokens of each position (the tokens a decoder can pick; the
    tail of the vocabulary can move by whole logits without any effect), how many
    positions pick a different arg-max, the first such position, and the uncached
    top-1 minus top-2 margin at the disagreeing positions (a near-tie is a small margin).
    """
    a, b = uncached.float(), cached.float()
    if a.shape != b.shape:
        raise ValueError(f"logit tables differ in shape: {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.shape[0] == 0:
        return {"positions": 0, "max_abs_diff": 0.0, "max_abs_diff_top_k": 0.0, "top_k": top_k,
                "mean_abs_diff": 0.0, "argmax_mismatches": 0, "first_argmax_mismatch": None,
                "bit_identical": True, "margins_at_mismatch": [], "max_abs_diff_per_position": [],
                "max_abs_diff_top_k_per_position": []}
    per_position = (a - b).abs().amax(-1)
    top = torch.topk(a, min(top_k, a.shape[-1]), dim=-1)
    per_position_top = (top.values - b.gather(-1, top.indices)).abs().amax(-1)
    differ = (a.argmax(-1) != b.argmax(-1)).nonzero().flatten().tolist()
    margin = top.values[:, 0] - top.values[:, 1] if top.values.shape[-1] > 1 else torch.zeros_like(per_position)
    return {"positions": int(a.shape[0]), "max_abs_diff": float(per_position.max()),
            "max_abs_diff_top_k": float(per_position_top.max()), "top_k": int(top.values.shape[-1]),
            "mean_abs_diff": float((a - b).abs().mean()), "argmax_mismatches": len(differ),
            "first_argmax_mismatch": differ[0] if differ else None, "bit_identical": bool(torch.equal(a, b)),
            "margins_at_mismatch": [float(margin[i]) for i in differ[:16]],
            "max_abs_diff_per_position": [float(v) for v in per_position],
            "max_abs_diff_top_k_per_position": [float(v) for v in per_position_top]}


@torch.no_grad()
def cached_vs_uncached_logits(model, input_ids: torch.Tensor, continuation: list[int]) -> dict:
    """Teacher-forced cache parity: the same tokens through one full pass and through prefill + 1-token steps.

    Both paths see ``input_ids`` followed by ``continuation``; the logits that predict
    each continuation token (and the token after the last one) are compared, so the
    comparison never branches on a near-tie the way free-running decoding does.
    """
    prompt = input_ids.shape[1]
    extra = torch.tensor([list(continuation)], dtype=input_ids.dtype, device=input_ids.device)
    full = torch.cat([input_ids, extra], dim=1)
    uncached = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits[0, prompt - 1:]
    uncached = uncached.float().clone()
    output = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=True)
    name, cache = _output_cache(output)
    rows = [output.logits[0, -1].float().clone()]
    for step in range(extra.shape[1]):
        seen = full[:, : prompt + step + 1]
        output = model(input_ids=extra[:, step: step + 1], attention_mask=torch.ones_like(seen), use_cache=True,
                       **{name: cache})
        _, cache = _output_cache(output)
        rows.append(output.logits[0, -1].float().clone())
    return dict(logit_gap_summary(uncached, torch.stack(rows)), prompt_tokens=int(prompt))


# ------------------------------------------------------------------- safe loading
def native_kernels_available() -> bool:
    """True when this env ships the native looped-MoE class (``transformers>=5.24.0``)."""
    import transformers

    version = tuple(int(p) for p in transformers.__version__.split(".")[:3] if p.isdigit())
    return version >= NATIVE_MIN_TRANSFORMERS and hasattr(transformers, "Inkling2LoopForConditionalGeneration")


def safe_from_pretrained(loader: Callable, checkpoint, **kwargs):
    """Call any HF ``from_pretrained`` with ``trust_remote_code=False`` strictly enforced."""
    return loader(checkpoint, **assert_safe_loader_kwargs(kwargs))


def load_native(checkpoint, **kwargs):
    """Native quantized load; raises :class:`NativeLoaderUnavailable` to trigger the fallback."""
    kwargs = assert_safe_loader_kwargs(kwargs)  # reject trust_remote_code before anything else
    if not native_kernels_available():
        raise NativeLoaderUnavailable(
            "transformers>=5.24.0 native kernels unavailable; use PackedExperts active-top-k "
            "dequantization + fake_quant_activation (parity over throughput)"
        )
    import transformers

    return transformers.Inkling2LoopForConditionalGeneration.from_pretrained(checkpoint, **kwargs)


# ------------------------------------------------------------------ memory layout
@dataclass(frozen=True)
class MemoryLayout:
    """Placement for text-only forensics: embed on CPU, unembed on GPU, no vision, MTP on demand."""

    gpu: str = "cuda"
    embed_prefixes: tuple[str, ...] = ("embed.", "model.embed.", "model.llm.embed.")
    unembed_prefixes: tuple[str, ...] = ("unembed.", "model.unembed.", "model.llm.unembed.")
    visual_prefixes: tuple[str, ...] = ("visual.", "model.visual.")
    mtp_prefixes: tuple[str, ...] = ("mtp.", "model.mtp.")

    def role(self, key: str) -> str:
        for role, prefixes in (("embed", self.embed_prefixes), ("unembed", self.unembed_prefixes),
                               ("visual", self.visual_prefixes), ("mtp", self.mtp_prefixes)):
            if key.startswith(prefixes):
                return role
        return "base"

    def device_for(self, key: str) -> str | None:
        """Target device, or ``None`` for tensors that must not be loaded (vision, resident MTP)."""
        return {"embed": "cpu", "visual": None, "mtp": None}.get(self.role(key), self.gpu)


def apply_memory_layout(model, layout: MemoryLayout = MemoryLayout(), *, embed_attr="embed",
                        unembed_attr="unembed", visual_attr="visual"):
    """Apply the layout to a loaded model: ``visual = None``, embed -> CPU, unembed -> GPU."""
    if hasattr(model, visual_attr):
        setattr(model, visual_attr, None)
    if getattr(model, embed_attr, None) is not None:
        getattr(model, embed_attr).to("cpu")
    if getattr(model, unembed_attr, None) is not None:
        getattr(model, unembed_attr).to(layout.gpu)
    return model


def _tensor_bytes(path) -> dict[str, int]:
    assert_safe_pickle_policy(path)
    sizes = {}
    with safe_open(path, framework="pt", device="cpu") as shard:
        for key in shard.keys():
            view = shard.get_slice(key)
            width = 1 if view.get_dtype() in {"U8", "I8", "BOOL", "F8_E4M3", "F8_E5M2"} else int(
                "".join(c for c in view.get_dtype() if c.isdigit())) // 8
            sizes[key] = math.prod(view.get_shape()) * width
    return sizes


def checkpoint_footprint(checkpoint_dir, layout: MemoryLayout = MemoryLayout()) -> dict[str, float]:
    """Resident GiB per role, read from safetensors headers without loading weights."""
    root = Path(checkpoint_dir)
    totals = dict.fromkeys(("base", "embed", "unembed", "visual", "mtp"), 0)
    for path in sorted({*checkpoint_index(root).values()} - {root / "mtp.safetensors"}):
        for key, size in _tensor_bytes(path).items():
            totals[layout.role(key)] += size
    if (root / "mtp.safetensors").exists():
        totals["mtp"] += sum(_tensor_bytes(root / "mtp.safetensors").values())
    return {f"{role}_gib": size / GIB for role, size in totals.items()}


@contextmanager
def mtp_on_demand(holder, mtp_path, *, device: str = "cpu", attr: str = "mtp"):
    """Load ``mtp.safetensors`` for a SpecGuard pass and unload it on exit (even on error).

    Yields a state dict with the loaded tensors and their measured ``mtp_gib``.
    """
    path = assert_safe_pickle_policy(mtp_path)
    if path.suffix != ".safetensors":
        raise UnsafeArtifactError(f"MTP weights must be safetensors, got {path.name}")
    if getattr(holder, attr, None) is not None:
        raise RuntimeError("MTP head is already resident; it must only be loaded on demand")
    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as shard:
        for key in shard.keys():
            tensors[key] = shard.get_tensor(key).to(device)
    state = dict(tensors=tensors, loaded=True,
                 mtp_gib=sum(t.numel() * t.element_size() for t in tensors.values()) / GIB)
    setattr(holder, attr, tensors)
    try:
        yield state
    finally:
        setattr(holder, attr, None)
        tensors.clear()
        state["loaded"] = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------- preflight
def mem_available_gib(meminfo: str = "/proc/meminfo") -> float | None:
    try:
        for line in Path(meminfo).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GIB
    except OSError:
        pass
    return None


def measure_tok_s(run: Callable[[], int]) -> float:
    """Tokens per second of ``run()``, which returns the number of tokens it processed."""
    start = time.perf_counter()
    tokens = run()
    return tokens / max(time.perf_counter() - start, 1e-9)


def preflight_report(*, base_weights_gib, unembed_gib, mtp_gib=0.0, sparse_delta_gib=0.0,
                     hardware="rtx5090", vram_total_gib=None, vram_free_gib=None,
                     mtp_resident=False, mode="overlay_path_a", prefill_tok_s=None,
                     decode_tok_s=None, mem_available=None) -> dict:
    """Headroom verdict for ``dynamic/preflight.json`` (Spec 03 §4.1).

    ``kv_headroom_gib`` is the measured free VRAM when ``vram_free_gib`` is given
    (taken after loading), otherwise the card total minus the resident weights.
    """
    if mode not in MIN_HEADROOM_GIB:
        raise ValueError(f"mode must be one of {sorted(MIN_HEADROOM_GIB)}")
    resident = base_weights_gib + unembed_gib + sparse_delta_gib + (mtp_gib if mtp_resident else 0.0)
    total = VRAM_GIB[hardware] if vram_total_gib is None else vram_total_gib
    headroom = total - resident if vram_free_gib is None else vram_free_gib
    ram = mem_available_gib() if mem_available is None else mem_available
    need = MIN_HEADROOM_GIB[mode]
    return dict(
        schema_version="1", hardware=hardware, mode=mode, vram_total_gib=total,
        base_weights_gib=base_weights_gib, unembed_gib=unembed_gib, mtp_gib=mtp_gib,
        mtp_resident=mtp_resident, sparse_delta_gib=sparse_delta_gib, resident_gib=resident,
        kv_headroom_gib=headroom, kv_headroom_source="measured" if vram_free_gib is not None else "estimated",
        required_headroom_gib=need, headroom_ok=headroom >= need,
        mem_available_gib=ram, required_mem_available_gib=MIN_MEM_AVAILABLE_GIB,
        ram_ok=ram is not None and ram >= MIN_MEM_AVAILABLE_GIB,
        prefill_tok_s=prefill_tok_s, decode_tok_s=decode_tok_s,
        estimated_headroom_by_hardware={name: size - resident for name, size in VRAM_GIB.items()},
    )


def write_preflight(session_dir, report: dict) -> Path:
    path = Path(session_dir) / "dynamic" / "preflight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
