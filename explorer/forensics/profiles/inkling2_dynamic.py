"""Dynamic interventions and logical addressing for the repeated Inkling text core."""

from collections import defaultdict
from contextlib import ExitStack
from copy import copy
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F
from torch.utils._pytree import tree_map

from ..diff_engine import checkpoint_index
from ..manifest import atomic_write_json
from ..overlay import _compare, _logits
from ..profile import LogicalSite, LogitHeadHandle
from .dense_dynamic import apply_dense_continuous_overlay, apply_dense_folded_overlay
from .inkling2_loop import CONTROLLER, Inkling2LoopProfile


def inkling2_logical_sites(
    model_handle=None,
    *,
    num_layers=24,
    loop_start=6,
    loop_end=18,
    passes=3,
    site="attn_res_state",
):
    """Execution order. loop_end is exclusive."""
    if model_handle is not None:
        cfg = model_handle.config.get("text_config", model_handle.config)
        num_layers = cfg.get("num_hidden_layers", num_layers)
        loop_start = cfg.get(
            "loop_layer_index_start", cfg.get("loop_start", loop_start)
        )
        loop_end = cfg.get("loop_layer_index_end", cfg.get("loop_end", loop_end))
        passes = cfg.get("loop_num_passes", cfg.get("num_loop_passes", passes))
    if not 0 <= loop_start < loop_end <= num_layers or passes < 1:
        raise ValueError("Invalid repeated core bounds")
    order = [(i, 1) for i in range(loop_start)]
    order.extend(
        (i, p) for p in range(1, passes + 1) for i in range(loop_start, loop_end)
    )
    order.extend((i, 1) for i in range(loop_end, num_layers))
    return [
        LogicalSite(f"L{i:02d}.P{p}.{site}", i, j, p, site)
        for j, (i, p) in enumerate(order)
    ]


@torch.no_grad()
def apply_inkling2_folded_overlay(model_handle, deltas, alpha):
    model = model_handle.model
    buffers = dict(model.named_buffers())
    handle = apply_dense_folded_overlay(
        model_handle, {k: v for k, v in deltas.items() if k not in buffers}, alpha
    )
    try:
        for key in deltas.keys() & buffers.keys():
            buf, spec = buffers[key], deltas[key]
            if buf.shape != spec.delta.shape or not buf.is_floating_point():
                raise ValueError(f"Incompatible buffer {key}")
            if alpha:
                handle.stack.callback(buf.copy_, buf.clone())
                buf.copy_(
                    buf.float()
                    + alpha * spec.recipe_scale * spec.delta.to(buf.device).float()
                )
            handle.applied_keys.add(key)
        return handle
    except BaseException:
        handle.restore()
        raise


def _fp32_forward(module, edits, alpha, controller):
    # Execute the architecture's own gating equations with FP32 inputs and weights.
    # A private parameter dictionary keeps the live module untouched.
    proxy = copy(module)
    proxy._parameters = module._parameters.copy()
    proxy._buffers = module._buffers.copy()
    for name, param in (
        *module.named_parameters(recurse=False),
        *module.named_buffers(recurse=False),
    ):
        if not param.is_floating_point():
            if name in edits:
                raise ValueError(f"Expected floating point overlay for {name}")
            continue
        value = param.detach().float()
        if name in edits:
            spec = edits[name]
            if spec.delta.shape != param.shape:
                raise ValueError(f"Incompatible controller delta {name}")
            value = value + alpha * spec.recipe_scale * spec.delta.to(value)
        storage = proxy._parameters if name in proxy._parameters else proxy._buffers
        storage[name] = value

    def forward(*args, **kwargs):
        dtype = next(
            t.dtype
            for t in torch.utils._pytree.tree_leaves((args, kwargs))
            if torch.is_tensor(t) and t.is_floating_point()
        )

        def cast(t, dt):
            return t.to(dt) if torch.is_tensor(t) and t.is_floating_point() else t

        a, kw = tree_map(lambda t: cast(t, torch.float32), (args, kwargs))
        with torch.autocast(
            device_type=next(proxy.parameters()).device.type, enabled=False
        ):
            result = proxy.forward(*a, **kw)
            return tree_map(lambda t: cast(t, dtype), result) if controller else result

    return forward


def _continuous(model_handle, deltas, alpha):
    ordinary, parents = {}, defaultdict(dict)
    for key, spec in deltas.items():
        name, _, attr = key.rpartition(".")
        module = model_handle.model.get_submodule(name)
        bare_router = name.split(".")[-1] in {"gate", "router"} and not isinstance(
            module, torch.nn.Linear
        )
        if CONTROLLER.search(key) or bare_router:
            parents[name][attr] = spec
        else:
            ordinary[key] = spec
    handle = apply_dense_continuous_overlay(model_handle, ordinary, alpha)
    try:
        for name, edits in parents.items():
            mod = model_handle.model.get_submodule(name)
            if edits.keys() - (mod._parameters.keys() | mod._buffers.keys()):
                raise KeyError(f"Unknown controller parameter on {name}")
            wrapped = _fp32_forward(mod, edits, alpha, "controllers" in name.split("."))
            if "forward" in vars(mod):
                handle.stack.callback(setattr, mod, "forward", mod.forward)
            else:
                handle.stack.callback(delattr, mod, "forward")
            mod.forward = wrapped
            handle.applied_keys.update(f"{name}.{k}" for k in edits)
        return handle
    except BaseException:
        handle.restore()
        raise


def _controller_keys(deltas):
    return frozenset(k for k in deltas if CONTROLLER.search(k))


def apply_inkling2_continuous_overlay(model_handle, deltas, alpha):
    keys = _controller_keys(deltas)
    if keys and keys != getattr(model_handle, "_verified_controller_keys", None):
        raise ValueError(
            "Run verify_controller_alpha0_identity before a continuous sweep"
        )
    return _continuous(model_handle, deltas, alpha)


@torch.inference_mode()
def verify_controller_alpha0_identity(model_handle, deltas, inputs, session_dir=None):
    model_handle._verified_controller_keys = None
    baseline = _logits(model_handle, inputs)
    overlay = _continuous(model_handle, deltas, 0.0)
    try:
        names = {k.rpartition(".")[0] for k in _controller_keys(deltas)}
        called = set()
        with ExitStack() as capture:
            for name in names:
                module = model_handle.model.get_submodule(name)
                hook = module.register_forward_pre_hook(
                    lambda m, args, n=name: called.add(n)
                )
                capture.callback(hook.remove)
            report = _compare(baseline, _logits(model_handle, inputs))
        report["unexercised_controllers"] = sorted(names - called)
    finally:
        overlay.restore()
    report["passed"] = (
        report["max_abs_logit_diff"] <= 0.001
        and report["greedy_token_mismatches"] == 0
        and not report["unexercised_controllers"]
    )
    path = (
        Path(session_dir or model_handle.checkpoint_path)
        / "dynamic/equivalence_check.json"
    )
    existing = json.loads(path.read_text()) if path.exists() else {}
    atomic_write_json(path, {**existing, "controller_alpha0": report})
    if not report["passed"]:
        raise ValueError(f"Controller identity gate failed: {report}")
    model_handle._verified_controller_keys = _controller_keys(deltas)
    return report


def load_inkling2_logit_head(checkpoint_path, device, opts, *, contract=None, live_model=None):
    path = Path(checkpoint_path)
    cfg = json.loads((path / "config.json").read_text())
    cfg = {**cfg, **cfg.get("text_config", {})}
    if contract is None:
        contract = Path(__file__).resolve().parents[2] / "cache/forensics/inkling2_contract_real.json"
    if isinstance(contract, (Path, str)):
        contract = json.loads(Path(contract).read_text())
    audit = (
        contract.post_head_logit_transforms
        if hasattr(contract, "post_head_logit_transforms")
        else contract["post_head_logit_transforms"]
    )
    if not audit["verified_from_source"]:
        raise ValueError("Standalone replay requires verified post-head transforms")
    transforms = set(audit["transforms"])
    if transforms - {"final_logit_softcapping", "lm_head_bias", "logit_scaling"}:
        raise ValueError("Unsupported post-head transform")
    cap = cfg.get("final_logit_softcapping")
    if cap is not None and (type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0):
        raise ValueError("Invalid final_logit_softcapping")
    if cap and "final_logit_softcapping" not in transforms:
        raise ValueError("Configured final_logit_softcapping missing from audited head")
    post = {}
    if "final_logit_softcapping" in transforms:
        post["final_logit_softcapping"] = cfg["final_logit_softcapping"]
    if "logit_scaling" in transforms:
        scale = cfg.get("logit_scale")
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("logit_scale must be a finite positive number")
        post["logit_scale"] = scale
    index = checkpoint_index(path)
    key = Inkling2LoopProfile().unembed_key(
        {**cfg, "tie_word_embeddings": False}, set(index)
    )
    keys = [key]
    if key.endswith(".weight") and key[:-6] + "bias" in index:
        keys.append(key[:-6] + "bias")
    if ("lm_head_bias" in transforms) != (len(keys) == 2):
        raise ValueError("Head bias disagrees with audited contract")
    if live_model is not None:
        if hasattr(live_model, "get_output_embeddings"):
            linear = live_model.get_output_embeddings()
        else:
            linear = live_model.get_submodule(key.removesuffix(".weight"))
    else:
        weights = []
        for k in keys:
            with safe_open(index[k], framework="pt", device=str(device)) as shard:
                tensor = shard.get_tensor(k)
                weights.append(tensor.clone() if tensor.device.type == "cpu" else tensor)

        def linear(hidden):
            return F.linear(hidden.to(weights[0]), *weights)

    def project(hidden):
        if hidden.numel() // hidden.shape[-1] > 256:
            raise ValueError("Replay at most 256 tokens per chunk")
        # Both audited HF head forwards upcast the projection before the tanh.
        logits = linear(hidden).float()
        cap = post.get("final_logit_softcapping")
        if cap:
            logits = (logits / cap).tanh() * cap
        return logits * post.get("logit_scale", 1)

    return LogitHeadHandle(path, tuple(keys), post, project)


def inkling2_restoration_groups(
    modified_keys, meta_map, *, loop_start=6, loop_end=18, passes=3
):
    groups = defaultdict(list)
    layers = set()
    for key in sorted(modified_keys):
        meta = meta_map[key]
        group, layer = meta.component_group, meta.physical_layer
        if layer is not None:
            layers.add(layer)
            band = (
                "entry"
                if layer < loop_start
                else "core"
                if layer < loop_end
                else "exit"
            )
            for name in ("layer_groups", f"layer_band:{band}", f"layer:{layer:02d}"):
                groups[name].append(key)
        if group.startswith("moe_router"):
            groups["moe_routers"].append(key)
        if (
            CONTROLLER.search(key)
            and layer is not None
            and loop_start <= layer < loop_end
        ):
            groups["loop_controllers"].append(key)
        if group.startswith("attn_") and group != "attn_res":
            groups["attention"].append(key)
            for head_slice in meta.extra.get("head_slices", ()):
                groups[f"attention:{key}:head:{head_slice}"].append(key)
        if meta.is_norm or "norm" in group or group in {"embed", "unembed", "lm_head"}:
            groups["norms_and_embeddings"].append(key)
        if len(meta.shape) >= 2:
            groups["singular_subspace"].append(key)
    for layer in sorted(layers):
        core = loop_start <= layer < loop_end
        for p in range(1, (passes if core else 1) + 1):
            for kind in ("attn_res_state", "router_logits", "controller_state"):
                if core or kind != "controller_state":
                    groups["pass_specific_activation_patch"].append(
                        f"L{layer:02d}.P{p}.{kind}"
                    )
    return dict(groups)
