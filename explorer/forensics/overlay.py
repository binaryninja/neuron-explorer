"""Resource locking, reversible profile dispatch and endpoint verification."""

from contextlib import contextmanager
import fcntl
from pathlib import Path

import torch

from .manifest import atomic_write_json, collect_resource_preflight, read_parquet_rows


@contextmanager
def acquire_gpu_lock(forensics_root):
    root = Path(forensics_root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".gpu.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def write_preflight_json(session_dir, **thresholds):
    report = collect_resource_preflight(**thresholds)
    atomic_write_json(Path(session_dir) / "dynamic/preflight.json", report)
    return report


class UnhandledModifiedKeysError(ValueError):
    def __init__(self, coverage):
        self.coverage = coverage
        super().__init__(
            f"Unhandled modified keys: {coverage['unhandled_modified_keys']}"
        )


def diff_rows(tensor_diff):
    if isinstance(tensor_diff, (str, Path)):
        return read_parquet_rows(tensor_diff)
    return tensor_diff


def audit_modified_key_coverage(
    tensor_diff, applied_keys, tied_alias_keys=(), skipped_unloaded_keys=()
):
    modified = {
        row["key"]
        for row in diff_rows(tensor_diff)
        if row["status"] != "byte_identical"
    }
    applied = modified.intersection(applied_keys)
    aliases = modified.intersection(tied_alias_keys) - applied
    skipped = modified.intersection(skipped_unloaded_keys) - applied - aliases
    missing = modified - applied - aliases - skipped
    report = dict(
        modified_keys_total=len(modified),
        applied_keys=sorted(applied),
        tied_alias_keys=sorted(aliases),
        skipped_unloaded_keys=sorted(skipped),
        unhandled_modified_keys=sorted(missing),
    )
    if missing:
        raise UnhandledModifiedKeysError(report)
    return report


@contextmanager
def apply_overlay(model_handle, profile, deltas, alpha, mode="folded", **kwargs):
    if mode == "folded":
        handle = profile.apply_folded_overlay(model_handle, deltas, alpha, **kwargs)
    elif mode == "fp32_continuous":
        handle = profile.apply_continuous_overlay(model_handle, deltas, alpha, **kwargs)
    else:
        raise ValueError(f"Unknown overlay mode {mode}")
    if handle is None:
        raise NotImplementedError(f"Profile does not implement {mode}")
    try:
        yield handle
    finally:
        handle.restore()


def _logits(handle, inputs):
    model = handle.model
    out = model(**inputs) if isinstance(inputs, dict) else model(inputs)
    return getattr(out, "logits", out).detach().float().clone()


def _compare(a, b):
    if a.shape != b.shape or not a.numel():
        raise ValueError("Expected matching nonempty logits")
    mismatches = a.argmax(-1) != b.argmax(-1)
    token_positions = mismatches.numel()
    count = mismatches.sum().item()
    return dict(
        token_positions=token_positions,
        greedy_token_mismatches=count,
        max_abs_logit_diff=(a - b).abs().max().item(),
        greedy_token_match_rate=1.0 if count == 0 else (token_positions - count) / token_positions,
    )


@torch.inference_mode()
def verify_overlay_equivalence(
    model_handle,
    target_handle,
    profile,
    deltas,
    inputs,
    tensor_diff,
    session_dir,
    *,
    skipped_unloaded_keys=(),
    atol=0.0,
    **overlay_kwargs,
):
    path = Path(session_dir) / "dynamic/equivalence_check.json"
    loaded_modules = dict(model_handle.model.named_modules())
    skipped = {
        key
        for key in skipped_unloaded_keys
        if key.rpartition(".")[0] not in loaded_modules
    }
    active = {key: spec for key, spec in deltas.items() if key not in skipped}
    with apply_overlay(model_handle, profile, active, 1.0, **overlay_kwargs) as handle:
        try:
            coverage = audit_modified_key_coverage(
                tensor_diff, handle.applied_keys, handle.tied_alias_keys, skipped
            )
        except UnhandledModifiedKeysError as err:
            atomic_write_json(path, {**err.coverage, "passed": False})
            raise
        metrics = _compare(
            _logits(model_handle, inputs), _logits(target_handle, inputs)
        )
        passed = (
            metrics["max_abs_logit_diff"] <= atol
            and metrics["greedy_token_mismatches"] == 0
        )
        report = {
            **coverage,
            **metrics,
            "mode_actual": handle.mode_actual,
            "passed": passed,
        }
        atomic_write_json(path, report)
        if not passed:
            raise ValueError(f"Overlay endpoint failed equivalence: {metrics}")
        return report


@torch.inference_mode()
def measure_endpoint_rounding_gap(model_handle, profile, deltas, inputs):
    with apply_overlay(model_handle, profile, deltas, 1.0):
        folded = _logits(model_handle, inputs)
    with apply_overlay(model_handle, profile, deltas, 1.0, "fp32_continuous"):
        return _compare(folded, _logits(model_handle, inputs))
