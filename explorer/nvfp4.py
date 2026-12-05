"""Load ModelOpt's mixed NVFP4/FP8 exports without losing PyTorch neuron hooks.

Weights stay packed on the GPU. ``weight`` exposes a temporary BF16 matrix for
the explorer's weight-space analyses; inference uses the original packed data.
"""
import copy
import json
from pathlib import Path

import config  # noqa: F401 — establish offline policy before importing HF/FlashInfer

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import Qwen3_5ForConditionalGeneration


@triton.jit
def _unpack_fp4(W, S, S2, O, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = tl.load(W + i // 2, i < COUNT, 0).to(tl.int32)
    q = (b >> ((i % 2) * 4)) & 15
    a = q & 7
    v = tl.where(a < 2, a * 0.5,
                 tl.where(a < 4, (a - 2) * 0.5 + 1,
                          tl.where(a < 6, a - 2, (a - 6) * 2 + 4)))
    v = tl.where(q >= 8, -v, v)
    scale = tl.load(S + i // 16, i < COUNT, 0.0).to(tl.float32) * tl.load(S2)
    tl.store(O + i, v * scale, i < COUNT)


def swizzle_scales(scales):
    """CUTLASS 128x4 scale storage, retaining the physical padded shape."""
    rows, cols = scales.shape
    data = F.pad(scales.view(torch.uint8), (0, -cols % 4, 0, -rows % 128))
    r, c = data.shape
    return data.reshape(r // 128, 4, 32, c // 4, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(r, c)


_NVFP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
              0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_NVFP4_LUT_CACHE = {}


def _nvfp4_lut(device):
    lut = _NVFP4_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_NVFP4_LUT, device=device, dtype=torch.float32)
        _NVFP4_LUT_CACHE[device] = lut
    return lut


class ModelOptLinear(torch.nn.Module):
    def __init__(self, in_features, out_features, algorithm):
        super().__init__()
        self.in_features, self.out_features, self.algorithm = in_features, out_features, algorithm
        self.bias = None
        for name in ("packed_weight", "weight_scale", "weight_scale_2", "input_scale"):
            self.register_buffer(name, None)

    @property
    def weight(self):
        if self.algorithm == "FP8":
            return (self.packed_weight.float() * self.weight_scale).to(torch.bfloat16)
        out = torch.empty((self.out_features, self.in_features), device=self.packed_weight.device, dtype=torch.bfloat16)
        _unpack_fp4[(triton.cdiv(out.numel(), 1024),)](
            self.packed_weight, self.weight_scale, self.weight_scale_2, out, out.numel(), 1024)
        return out

    def input_ceiling(self):
        """Calibrated input quantization clipping ceiling, or None if uncalibrated."""
        if self.input_scale is None:
            return None
        factor = 448.0 if self.algorithm == "FP8" else 6.0 * 448.0
        return float(self.input_scale) * factor

    def column(self, n):
        """Decode one weight column [out_features] as float32 matching self.weight[:, n].float() without full unpack."""
        n = int(n)
        if not 0 <= n < self.in_features:
            raise IndexError(f"column {n} out of range for in_features={self.in_features}")
        if self.algorithm == "FP8":
            val = self.packed_weight[:, n].float()
            sc = self.weight_scale
            if sc.numel() > 1:
                sc = torch.broadcast_to(sc, self.packed_weight.shape)[:, n].float()
            else:
                sc = sc.reshape(()).float()
            return (val * sc).to(torch.bfloat16).float().detach()
        byte = self.packed_weight[:, n // 2].long()
        code = ((byte >> 4) & 15) if (n & 1) else (byte & 15)
        lut = _nvfp4_lut(byte.device)
        sc = self.weight_scale[:, n // 16].float() * self.weight_scale_2.reshape(()).float()
        return (lut[code] * sc).to(torch.bfloat16).float().detach()

    def columns(self, indices):
        """Decode selected weight columns [out_features, K] as float32 matching self.weight[:, indices].float()."""
        idx = torch.as_tensor(indices, device=self.packed_weight.device, dtype=torch.long)
        if idx.ndim != 1:
            raise ValueError("indices must be 1D")
        if idx.numel() == 0:
            return torch.empty((self.out_features, 0), device=self.packed_weight.device, dtype=torch.float32)
        if int(idx.min()) < 0 or int(idx.max()) >= self.in_features:
            raise IndexError(f"column index out of range for in_features={self.in_features}")
        if self.algorithm == "FP8":
            val = self.packed_weight[:, idx].float()
            sc = self.weight_scale
            if sc.numel() > 1:
                sc = torch.broadcast_to(sc, self.packed_weight.shape)[:, idx].float()
            else:
                sc = sc.reshape(()).float()
            return (val * sc).to(torch.bfloat16).float().detach()
        bytes_ = self.packed_weight[:, idx // 2].long()
        shift = ((idx & 1) * 4).unsqueeze(0)
        codes = (bytes_ >> shift) & 15
        lut = _nvfp4_lut(bytes_.device)
        sc = self.weight_scale[:, idx // 16].float() * self.weight_scale_2.reshape(()).float()
        return (lut[codes] * sc).to(torch.bfloat16).float().detach()

    def prepare(self):
        if self.algorithm == "NVFP4":
            self.register_buffer("swizzled_scale", swizzle_scales(self.weight_scale))
            self.register_buffer("input_multiplier", self.input_scale.reciprocal())
            self.register_buffer("alpha", (self.input_scale * self.weight_scale_2).reshape(1))

    def forward(self, x):
        shape = x.shape[:-1]
        x = x.reshape(-1, self.in_features).contiguous()
        if self.algorithm == "FP8":
            q = (x.float() / self.input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            # cuBLAS requires a multiple of 16 rows for scaled FP8 GEMM.
            rows = q.shape[0]
            if rows % 16:
                q = F.pad(q.view(torch.uint8), (0, 0, 0, -rows % 16)).view(torch.float8_e4m3fn)
            out = torch._scaled_mm(q, self.packed_weight.T,
                                   scale_a=self.input_scale.reshape(1), scale_b=self.weight_scale.reshape(1),
                                   out_dtype=torch.bfloat16)[:rows]
        else:
            from flashinfer import fp4_quantize, mm_fp4
            q, scale = fp4_quantize(x, self.input_multiplier, backend="cute-dsl")
            scale = scale.reshape(-1, self.in_features // 16)
            out = mm_fp4(q, self.packed_weight.T, scale, self.swizzled_scale.T,
                         self.alpha, backend="cute-dsl")
        return out.reshape(*shape, self.out_features)


def load_modelopt(model_id, config, device, revision=None):
    if device != "cuda" or torch.cuda.get_device_capability()[0] != 12:
        raise RuntimeError("This NVFP4 adapter requires a Blackwell SM120/121 GPU (e.g. RTX 5090).")
    cfg = copy.deepcopy(config)
    quant = cfg.quantization_config
    if quant.get("quant_algo") != "MIXED_PRECISION":
        raise ValueError("Expected a ModelOpt mixed NVFP4/FP8 checkpoint")
    del cfg.quantization_config
    cfg._attn_implementation = "sdpa"
    with init_empty_weights():
        model = Qwen3_5ForConditionalGeneration(cfg)
    model.model.visual = None
    expected = set(model.state_dict())
    for name, spec in quant["quantized_layers"].items():
        if spec["quant_algo"] not in ("NVFP4", "FP8"):
            raise ValueError(f"Unsupported quantization for {name}: {spec}")
        layer = model.get_submodule(name)
        if layer.bias is not None:
            raise ValueError(f"Quantized bias is not supported: {name}")
        parent, attr = name.rsplit(".", 1) if "." in name else ("", name)
        replacement = ModelOptLinear(layer.in_features, layer.out_features, spec["quant_algo"])
        setattr(model.get_submodule(parent), attr, replacement)
        expected.update(f"{name}.{key}" for key in ("input_scale", "weight_scale"))
        if spec["quant_algo"] == "NVFP4":
            expected.add(f"{name}.weight_scale_2")
    folder = Path(model_id)
    if not folder.is_dir():
        folder = Path(snapshot_download(model_id, revision=revision, local_files_only=True,
                                        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"]))
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    loaded = set()
    for shard in sorted(set(index["weight_map"].values())):
        print(f"Loading {shard}", flush=True)
        with safe_open(str(folder / shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(("model.visual.", "mtp.", "model.mtp.")):
                    continue
                if key not in expected:
                    raise ValueError(f"Unexpected checkpoint tensor: {key}")
                parent, attr = key.rsplit(".", 1)
                module = model.get_submodule(parent)
                # Embedding lookup needs very little compute. Keeping its 2.4 GiB
                # table in RAM leaves room for inspection alongside desktop apps.
                target = "cpu" if key.endswith("embed_tokens.weight") else device
                value = f.get_tensor(key).to(target)
                if isinstance(module, ModelOptLinear):
                    setattr(module, "packed_weight" if attr == "weight" else attr, value)
                else:
                    setattr(module, attr, torch.nn.Parameter(value, requires_grad=False))
                loaded.add(key)
    if missing := expected - loaded:
        raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
    for module in model.modules():
        for name, value in list(module._buffers.items()):
            if value is not None:
                setattr(module, name, value.to(device))
        if isinstance(module, ModelOptLinear):
            module.prepare()
    embedding = model.model.language_model.embed_tokens
    embedding.register_forward_pre_hook(lambda mod, args: (args[0].cpu(),))
    embedding.register_forward_hook(lambda mod, args, out: out.to(device))
    model.requires_grad_(False)
    torch.cuda.empty_cache()
    return model
