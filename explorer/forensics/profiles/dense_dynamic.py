"""Dense checkpoint loading, logical capture sites and reversible interventions."""

from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from ..diff_engine import checkpoint_index
from ..non_tensor_diff import assert_same_token_alignment
from ..profile import LogicalSite, LogitHeadHandle, ModelHandle
from ..schemas import assert_safe_loader_kwargs
from .dense import DenseProfile


PACKED_BUFFERS = ("packed_weight", "weight_scale", "weight_scale_2", "input_scale")
POST_HEAD = ("final_logit_softcapping", "logit_scale", "vocab_mask")


def _loader_kwargs(opts):
    return assert_safe_loader_kwargs(
        dict(
            trust_remote_code=opts.trust_remote_code,
            local_files_only=opts.local_files_only,
        )
    )


def load_dense_model(checkpoint_path, device, opts):
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
    )

    kwargs = _loader_kwargs(opts)
    config = AutoConfig.from_pretrained(checkpoint_path, **kwargs)
    if (getattr(config, "quantization_config", None) or {}).get(
        "quant_algo"
    ) == "MIXED_PRECISION":
        from explorer.nvfp4 import load_modelopt

        model = load_modelopt(checkpoint_path, config, str(device))
    else:
        loader = (
            AutoModelForImageTextToText
            if hasattr(config, "vision_config")
            else AutoModelForCausalLM
        )
        model = loader.from_pretrained(
            checkpoint_path,
            config=config,
            use_safetensors=True,
            dtype=opts.dtype or "auto",
            **kwargs,
        )
        if not opts.load_vision and hasattr(model.base_model, "visual"):
            model.base_model.visual = None
        model.to(device)
    return ModelHandle(
        model.eval(), config.to_dict(), Path(checkpoint_path), "dense_decoder", device
    )


def _packed(mod):
    return all(hasattr(mod, attr) for attr in ("packed_weight", "algorithm", "prepare"))


def _quantized_input(x, algorithm, scale):
    if algorithm == "FP8":
        return (x.float() / scale).clamp(-448, 448).to(
            torch.float8_e4m3fn
        ).float() * scale
    if algorithm != "NVFP4":
        raise ValueError(f"Unsupported packed algorithm {algorithm}")
    from flashinfer import fp4_quantize

    packed, blocks = fp4_quantize(
        x.reshape(-1, x.shape[-1]).contiguous(),
        scale.reciprocal(),
        is_sf_swizzled_layout=False,
        backend="cute-dsl",
    )
    return _decode_fp4(packed, blocks.view(torch.float8_e4m3fn), scale).reshape_as(x)


def _decode_fp4(packed, blocks, scale):
    values = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
    lut = torch.tensor(values + tuple(-v for v in values), device=packed.device)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    decoded = lut[codes].reshape(packed.shape[0], -1, 16)
    return (
        decoded * blocks.float().reshape(decoded.shape[:2]).unsqueeze(-1) * scale
    ).flatten(1)


def _post_config(config):
    merged = {**config, **config.get("text_config", {})}
    return {k: merged[k] for k in POST_HEAD if merged.get(k) is not None}


def _head_projection(weights, config):
    key = DenseProfile().unembed_key(config, set(weights))
    prefix = key.rpartition(".")[0]
    weight = weights[key]
    bias = next((v for k, v in weights.items() if k.endswith(".bias")), None)
    scale = weights.get(prefix + ".weight_scale")
    if scale is None:
        return lambda h: F.linear(h.to(weight), weight, bias)
    outer = weights.get(prefix + ".weight_scale_2")
    algorithm = "FP8" if outer is None else "NVFP4"
    input_scale = weights[prefix + ".input_scale"]
    if weight.is_cuda:
        from explorer.nvfp4 import ModelOptLinear

        width = weight.shape[1] * (2 if outer is not None else 1)
        head = ModelOptLinear(width, weight.shape[0], algorithm)
        head.packed_weight, head.weight_scale = weight, scale
        head.weight_scale_2, head.input_scale = outer, input_scale
        head.prepare()

        def project(h):
            logits = head(h.to(weight.device))
            return logits if bias is None else logits + bias

        return project
    decoded = (
        weight.float() * scale if outer is None else _decode_fp4(weight, scale, outer)
    )

    def project(h):
        x = _quantized_input(h.to(weight.device), algorithm, input_scale)
        logits = F.linear(x, decoded).to(torch.bfloat16)
        return logits if bias is None else logits + bias

    return project


def build_logit_head_handle(
    model_or_weights,
    config,
    checkpoint_path,
    head_tensor_keys=None,
    post_head_config=None,
):
    """Build a live module projection or an independent head from checkpoint tensors."""
    keys = set(head_tensor_keys or ())
    if isinstance(model_or_weights, Mapping):
        keys.update(model_or_weights)
        project = _head_projection(model_or_weights, config)
    else:
        model = model_or_weights
        head = (
            model.get_output_embeddings()
            if hasattr(model, "get_output_embeddings")
            else model.lm_head
        )
        prefix = next(k for k, m in model.named_modules() if m is head)
        for name in head.state_dict():
            if _packed(head) and name not in (*PACKED_BUFFERS, "bias"):
                continue
            key = prefix + "." + ("weight" if name == "packed_weight" else name)
            if name == "weight" and any(
                k.endswith("embed_tokens.weight") for k in keys
            ):
                continue
            keys.add(key)
        project = head
    transforms = _post_config(config)
    transforms.update(post_head_config or {})
    if torch.is_tensor(transforms.get("vocab_mask")):
        transforms["vocab_mask"] = transforms["vocab_mask"].tolist()

    def project_logits(hidden):
        logits = project(hidden)
        cap = transforms.get("final_logit_softcapping")
        if cap:
            logits = (logits / cap).tanh() * cap
        if "logit_scale" in transforms:
            logits = logits * transforms["logit_scale"]
        if "vocab_mask" in transforms:
            allowed = torch.as_tensor(
                transforms["vocab_mask"], device=logits.device, dtype=torch.bool
            )
            logits = logits.masked_fill(~allowed, -torch.inf)
        return logits

    return LogitHeadHandle(
        Path(checkpoint_path), tuple(sorted(keys)), transforms, project_logits
    )


def dense_head_keys(checkpoint_path, config):
    index = checkpoint_index(checkpoint_path)
    weight = DenseProfile().unembed_key(config, set(index))
    prefixes = {
        weight.rpartition(".")[0],
        "lm_head",
        "language_model.lm_head",
        "model.lm_head",
    }
    keys = [key for key in index if key.rpartition(".")[0] in prefixes]
    return {key: index[key] for key in keys}


def load_dense_logit_head(checkpoint_path, device, opts):
    _loader_kwargs(opts)
    config = json.loads((Path(checkpoint_path) / "config.json").read_text())
    keys = dense_head_keys(checkpoint_path, config)
    weights = {}
    for key, shard in keys.items():
        with safe_open(shard, framework="pt", device=str(device)) as f:
            weights[key] = f.get_tensor(key)
    return build_logit_head_handle(weights, config, checkpoint_path)


def _sites(handle):
    model = handle.model
    layers = next(
        m
        for n, m in model.named_modules()
        if n.split(".")[-1] == "layers"
        and isinstance(m, torch.nn.ModuleList)
        and "visual" not in n.split(".")
    )
    for i, layer in enumerate(layers):
        yield i, "resid_post", layer
        for attn, proj in (("self_attn", "o_proj"), ("linear_attn", "out_proj")):
            if hasattr(layer, attn):
                attention = getattr(layer, attn)
                yield i, "attn_out", getattr(attention, proj)
                if attn == "self_attn":
                    yield i, "attn_logits", attention
        yield i, "mlp_act", layer.mlp.down_proj
    yield len(layers) - 1, "output_logits", model


def dense_logical_sites(model_handle, non_tensor_diff=None):
    if non_tensor_diff is not None:
        assert_same_token_alignment(non_tensor_diff)
    return [
        LogicalSite(f"L{i:02d}.{kind}", i, i, 0, kind)
        for i, kind, _ in _sites(model_handle)
    ]


def attach_dense_capture_hooks(model_handle, sites, sink, non_tensor_diff=None):
    if non_tensor_diff is not None:
        assert_same_token_alignment(non_tensor_diff)
    stack = ExitStack()
    requested = set(sites)

    def capture(site, kind, mod, args, out):
        if kind == "attn_logits":
            if not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
                raise ValueError(
                    "Attention summaries require eager attention with output_attentions=True"
                )
            probs = out[1].detach().float()
            entropy = -torch.special.xlogy(probs, probs).sum(-1, keepdim=True)
            positions = probs.topk(min(8, probs.shape[-1])).indices
            tensor = torch.cat((entropy, positions), dim=-1)
        elif kind == "output_logits":
            tensor = getattr(out, "logits", out)
        else:
            tensor = out[0] if isinstance(out, tuple) else out
        sink.record(site, tensor.detach())

    with stack:
        for i, kind, module in _sites(model_handle):
            site = f"L{i:02d}.{kind}"
            if site not in requested:
                continue
            requested.remove(site)
            if kind == "mlp_act":
                hook = module.register_forward_pre_hook(
                    lambda m, args, s=site: sink.record(s, args[0].detach())
                )
            else:
                hook = module.register_forward_hook(partial(capture, site, kind))
            stack.callback(hook.remove)
        if requested:
            raise KeyError(f"Unknown capture sites: {sorted(requested)}")
        return _Hooks(stack.pop_all())


class _Hooks:
    def __init__(self, stack):
        self.stack = stack

    def remove(self):
        self.stack.close()


class _Overlay:
    def __init__(self, mode):
        self.stack = ExitStack()
        self.mode_actual = mode
        self.applied_keys = set()
        self.tied_alias_keys = set()
        self.input_scale_differs = False

    @torch.no_grad()
    def restore(self):
        self.stack.close()


def _packed_edit(handle, mod, name, spec, alpha, target, projected):
    """Target buffers describe a complete module. Omit them for a projected endpoint."""
    if target is not None:
        required = {k for k in PACKED_BUFFERS if getattr(mod, k, None) is not None}
        if set(target) != required:
            raise ValueError(
                f"Expected full packed buffers for {name}: {sorted(required)}"
            )
        if alpha in (0, 1) and not projected:
            handle.mode_actual = "packed_buffer_swap"
            handle.stack.callback(mod.prepare)
            for key, value in target.items():
                old = getattr(mod, key)
                if old.shape != value.shape or old.dtype != value.dtype:
                    raise ValueError(f"Incompatible packed buffer {name}.{key}")
                handle.stack.callback(setattr, mod, key, old)
                if alpha == 1:
                    setattr(mod, key, value.to(old.device))
                handle.applied_keys.add(
                    f"{name}.{'weight' if key == 'packed_weight' else key}".lstrip(".")
                )
            mod.prepare()
            return
        if alpha not in (0, 1):
            handle.input_scale_differs |= not torch.equal(
                mod.input_scale, target["input_scale"].to(mod.input_scale)
            )
    if spec is None:
        raise ValueError(
            f"Non-endpoint packed overlay requires decoded delta for {name}"
        )
    delta = spec.delta.to(device=mod.packed_weight.device, dtype=torch.float32)
    factor = alpha * spec.recipe_scale

    def correct(module, args, out):
        x = _quantized_input(args[0], module.algorithm, module.input_scale)
        return (out.float() + factor * F.linear(x, delta)).to(out.dtype)

    handle.stack.callback(mod.register_forward_hook(correct).remove)
    handle.mode_actual = "packed_quantized_input_fp_hook"


@torch.no_grad()
def apply_dense_folded_overlay(
    model_handle, deltas, alpha, *, packed_target_buffers=None, projected_modules=()
):
    model = model_handle.model
    params = dict(model.named_parameters(remove_duplicate=False))
    aliases = defaultdict(list)
    for key, param in params.items():
        aliases[param.data_ptr()].append(key)
    handle = _Overlay("folded")
    targets = packed_target_buffers or {}
    try:
        for name, mod in model.named_modules():
            if not _packed(mod) or not (
                name in targets or f"{name}.weight".lstrip(".") in deltas
            ):
                continue
            key = f"{name}.weight".lstrip(".")
            _packed_edit(
                handle,
                mod,
                name,
                deltas.get(key),
                alpha,
                targets.get(name),
                name in projected_modules,
            )
            handle.applied_keys.add(key)
        for key, spec in deltas.items():
            if key in handle.applied_keys or key in handle.tied_alias_keys:
                continue
            if key not in params:
                raise KeyError(key)
            param = params[key]
            if not param.is_floating_point() or param.shape != spec.delta.shape:
                raise ValueError(f"Incompatible floating delta for {key}")
            group = aliases[param.data_ptr()]
            delta = (
                spec.delta.to(device=param.device, dtype=torch.float32)
                * spec.recipe_scale
            )
            for alias in group:
                other = deltas.get(alias)
                if (
                    alias != key
                    and other is not None
                    and not torch.equal(
                        delta, other.delta.to(delta) * other.recipe_scale
                    )
                ):
                    raise ValueError(
                        f"Conflicting edits to tied parameters {key} and {alias}"
                    )
            if alpha:
                handle.stack.callback(param.copy_, param.detach().clone())
                param.copy_(param.float() + alpha * delta)
            handle.applied_keys.add(key)
            handle.tied_alias_keys.update(set(group) - {key})
        return handle
    except BaseException:
        handle.restore()
        raise


def _continuous_hook(module, edits, alpha, terminal):
    def correct(mod, args, out):
        x = args[0]
        if isinstance(mod, torch.nn.Linear):
            correction = edits.get("bias", 0)
            if "weight" in edits:
                correction = F.linear(x.float(), edits["weight"]) + correction
        elif isinstance(mod, torch.nn.Embedding):
            correction = F.embedding(x, edits["weight"], padding_idx=mod.padding_idx)
            if hasattr(mod, "embed_scale"):
                correction = correction * mod.embed_scale.to(mod.weight.dtype)
        elif isinstance(mod, torch.nn.LayerNorm):
            norm = F.layer_norm(x.float(), mod.normalized_shape, eps=mod.eps)
            correction = norm * edits.get("weight", 0) + edits.get("bias", 0)
        else:
            eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
            if eps is None:
                eps = torch.finfo(x.dtype).eps
            x32 = x.float()
            norm = x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
            if type(mod).__name__.endswith("RMSNormGated"):
                norm = norm * F.silu(args[1].float())
            correction = norm * edits["weight"] + edits.get("bias", 0)
        updated = out.float() + alpha * correction
        # Downstream native kernels consume the original activation dtype. Keep
        # the terminal correction in FP32 for sub-ULP logit comparisons.
        return updated if terminal else updated.to(out.dtype)

    return module.register_forward_hook(correct)


def apply_dense_continuous_overlay(model_handle, deltas, alpha):
    model = model_handle.model
    params = dict(model.named_parameters(remove_duplicate=False))
    by_storage = {}
    for key, spec in deltas.items():
        param = params[key]
        if spec.delta.shape != param.shape:
            raise ValueError(f"Delta shape mismatch for {key}")
        edit = (
            spec.delta.detach().to(device=param.device, dtype=torch.float32)
            * spec.recipe_scale
        )
        old = by_storage.setdefault(param.data_ptr(), edit)
        if not torch.equal(old, edit):
            raise ValueError(f"Conflicting edits to tied parameter {key}")
    handle = _Overlay("fp32_continuous")
    groups = defaultdict(dict)
    for key, param in params.items():
        if param.data_ptr() in by_storage:
            name, _, attr = key.rpartition(".")
            groups[name][attr] = by_storage[param.data_ptr()]
            (handle.applied_keys if key in deltas else handle.tied_alias_keys).add(key)
    try:
        for name, edits in groups.items():
            mod = model.get_submodule(name)
            if (
                not isinstance(
                    mod, (torch.nn.Linear, torch.nn.Embedding, torch.nn.LayerNorm)
                )
                and "rmsnorm" not in type(mod).__name__.lower()
            ) or edits.keys() - {"weight", "bias"}:
                raise NotImplementedError(f"Unsupported continuous overlay on {name}")
            terminal = mod is model or name.split(".")[-1] == "lm_head"
            if hasattr(model, "get_output_embeddings"):
                terminal |= mod is model.get_output_embeddings()
            handle.stack.callback(_continuous_hook(mod, edits, alpha, terminal).remove)
        return handle
    except BaseException:
        handle.restore()
        raise
