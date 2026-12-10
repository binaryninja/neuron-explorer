"""Reversible LoRA interventions for inference on a loaded base model."""

from contextlib import ExitStack, contextmanager
import math

import torch
from torch.nn import functional as F

from ..causal import ALIGNED_ALPHA_GRID
from .lora import exact_lora_qr_svd, load_audited
from .recipe_audit import verify_mode_b_lora_merge


class UnsupportedAdapterError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__(f"unsupported_config: {report['reason']}")


def _linear_hook(a, b, scale):
    def add_update(module, args, kwargs, output):
        x = args[0] if args else kwargs["input"]
        with torch.autocast(x.device.type, enabled=False):
            update = F.linear(F.linear(x.float(), a), b)
            return (output.float() + update * scale).to(output.dtype)

    return add_update


@contextmanager
def apply_lora_hot_swap(model, directory, *, alpha=1.0, intervention=None):
    audit, weights = load_audited(directory)
    if audit["status"] != "supported":
        raise UnsupportedAdapterError(audit)
    if not math.isfinite(alpha):
        raise ValueError("Non-finite alpha")
    if intervention and intervention[0] not in audit["modules"]:
        raise ValueError("Unknown intervention module")
    fan = audit["config"].get("fan_in_fan_out", False)
    with ExitStack() as cleanup:
        for key, source in audit["overrides"].items():
            parent, _, attr = key.rpartition(".")
            module = model.get_submodule(parent)
            original = module.get_parameter(attr)
            saved = weights[source].to(original.device)
            if original.shape != saved.shape:
                raise ValueError(f"Override shape mismatch: {key}")
            value = (
                saved
                if alpha == 1
                else torch.lerp(original.detach().float(), saved.float(), alpha)
            )
            setattr(
                module,
                attr,
                torch.nn.Parameter(
                    value.to(original), requires_grad=original.requires_grad
                ),
            )
            cleanup.callback(setattr, module, attr, original)
        for name, spec in audit["modules"].items():
            module = model.get_submodule(name)
            a, b = (
                weights[spec[k]].to(module.weight.device, torch.float32)
                for k in ("A", "B")
            )
            storage_shape = (
                (a.shape[1], b.shape[0]) if fan else (b.shape[0], a.shape[1])
            )
            if tuple(module.weight.shape) != storage_shape:
                raise ValueError(f"LoRA shape mismatch: {name}")
            # Linear contracts along the last weight axis. GPT Conv1D stores (in,out).
            if isinstance(module, torch.nn.Linear):
                if fan:
                    a, b = b.T, a.T
            elif type(module).__name__ != "Conv1D" or not fan:
                raise ValueError(f"Unsupported affine forward for {name}")
            scale = spec["scale"]
            if intervention and name == intervention[0]:
                _, component, mode = intervention
                u, s, vh = exact_lora_qr_svd(a, b, scale)
                if mode not in {"ablate", "isolate"} or not 1 <= component <= len(s):
                    raise ValueError("Expected ablate/isolate and one-based component")
                keep = torch.arange(1, len(s) + 1, device=s.device) == component
                if mode == "ablate":
                    keep = ~keep
                a, b, scale = vh[keep].float(), (u[:, keep] * s[keep]).float(), 1.0
            handle = module.register_forward_hook(
                _linear_hook(a, b, alpha * scale), with_kwargs=True
            )
            cleanup.callback(handle.remove)
        yield model


def apply_lora_rank1_intervention(
    model, directory, module, component, mode="ablate", *, alpha=1.0
):
    return apply_lora_hot_swap(
        model, directory, alpha=alpha, intervention=(module, component, mode)
    )


def run_lora_alpha_sweep(model, directory, evaluate):
    results = []
    for alpha in ALIGNED_ALPHA_GRID:
        with apply_lora_hot_swap(model, directory, alpha=alpha):
            results.append(dict(alpha=alpha, value=float(evaluate(model))))
    return results


def verify_lora_merge_equivalence(
    base, target, B, A, scale=1.0, *, arithmetic_scope, fan_in_fan_out=False, **options
):
    if fan_in_fan_out:
        B, A = A.T, B.T
    return verify_mode_b_lora_merge(
        base, target, B, A, scale, arithmetic_scope=arithmetic_scope, **options
    )
