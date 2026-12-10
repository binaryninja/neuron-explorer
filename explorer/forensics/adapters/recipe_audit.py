"""Offline arithmetic provenance checks. Recipe artifacts are strictly data."""

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
import hashlib
import json
import math
import re
import struct

import numpy as np
import torch
from safetensors import safe_open

from ..manifest import sha256_file
from ..schemas import assert_safe_pickle_policy, UnsafeArtifactError
from ..controls import apply_bh_fdr

BF = torch.bfloat16
RECIPES = (
    "fp32_scale_fp32_accum_rtne",
    "fp64_scale_fp64_accum_rtne",
    "fp32_scale_fp64_accum_rtne",
    "fp32_fma_rtne",
    "bf16_mul_then_add",
    "fp32_mul_bf16_add",
)
EXACT = "EXACT_BIT_MATCH"
RESIDUAL = "UNEXPLAINED_RESIDUAL"
SIGNED_ZERO = "EXACT_VALUE_MATCH_SIGNED_ZERO_DIFF"
VERIFIED = "TOLERANCE_AND_STRUCTURE_VERIFIED"
CHUNK = 262144


class TensorStore(Mapping):
    """Index local shards from their actual headers. Load one tensor on demand."""

    def __init__(self, source):
        self.source_file = None
        self.files = {}
        self.index = {}
        self.memory = {}
        if isinstance(source, Mapping):
            self.memory = source
            return
        path = Path(source)
        self.source_file = path if path.is_file() else None
        paths = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
        if not paths:
            raise ValueError(f"No safetensors in {path}")
        for p in paths:
            assert_safe_pickle_policy(p, weights_only=True)
            if p.suffix == ".safetensors":
                with safe_open(p, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k in self.index:
                            raise ValueError(f"Duplicate tensor {k}")
                        self.index[k] = p
                self.files[p.name] = p
            elif p.suffix in {".pt", ".bin", ".pth"}:
                self.memory = torch.load(p, weights_only=True, map_location="cpu")
                if not isinstance(self.memory, Mapping):
                    raise ValueError("Expected a tensor mapping")
            else:
                raise UnsafeArtifactError(f"Unsupported tensor artifact: {p}")

    def __iter__(self):
        return iter(self.index or self.memory)

    def __len__(self):
        return len(self.index or self.memory)

    def __contains__(self, key):
        return key in self.index or key in self.memory

    def __getitem__(self, key):
        if key in self.index:
            with safe_open(self.index[key], framework="pt", device="cpu") as f:
                return f.get_tensor(key)
        tensor = self.memory[key]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Expected tensor at {key}")
        return tensor.detach().cpu()


def _store(source):
    return source if isinstance(source, TensorStore) else TensorStore(source)


def _raw(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _chunks(tensor):
    return tensor.reshape(-1).split(CHUNK)


def _bf64(x):
    """Round directly to BF16, avoiding a second rounding via FP32."""
    _, exponent = torch.frexp(x)
    step = torch.exp2((exponent - 8).clamp(min=-133).double())
    return ((x / step).round() * step).to(BF)


def _fold(base, delta, scale, recipe):
    b, d = base.float(), delta.float()
    s = float(np.float32(scale))
    if recipe in RECIPES[1:3]:
        return _bf64(b.double() + d.double() * (scale if recipe == RECIPES[1] else s))
    if recipe == "fp32_fma_rtne":
        # FP64 represents the product of two finite FP32 operands exactly.
        # Correct double rounding at an FP32 midpoint using the TwoSum error.
        product = d.double() * s
        summed = product + b.double()
        z = summed - product
        err = (product - (summed - z)) + (b.double() - z)
        rounded = summed.float()
        neighbor = torch.nextafter(
            rounded, torch.where(summed > rounded.double(), torch.inf, -torch.inf)
        )
        midpoint = (rounded.double() + neighbor.double()) / 2
        switch = (summed == midpoint) & (
            (neighbor.double() - rounded.double()) * err > 0
        )
        return torch.where(switch, neighbor, rounded).to(BF)
    if recipe == "bf16_mul_then_add":
        product = delta.to(BF) * torch.tensor(scale, dtype=BF)
    else:
        product = d * s
    if recipe in RECIPES[-2:]:
        product = product.to(BF)
    return (b + product.float()).to(BF)


def _header(path):
    with path.open("rb") as f:
        prefix = f.read(8)
        (size,) = struct.unpack("<Q", prefix)
        if size > 100_000_000:
            raise ValueError("Invalid safetensors header length")
        return prefix + f.read(size)


def _checksums(target, weights_sha256):
    if weights_sha256 is None:
        return {}
    result = {}
    for line in Path(weights_sha256).read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        if name in result or not re.fullmatch("[0-9a-fA-F]{64}", digest):
            raise ValueError("Invalid checksum manifest")
        result[name] = (
            name in target.files and sha256_file(target.files[name]) == digest.lower()
        )
    for name in target.files:
        result.setdefault(name, False)
    if not result:
        raise ValueError("Empty checksum manifest")
    return result


def _shard_match(base, target, deltas, scale):
    if not base.files or len(base.files) != len(target.files):
        return False
    hashes = {}
    for name, path in base.files.items():
        header = _header(path)
        entries = json.loads(header[8:])
        entries.pop("__metadata__", None)
        target_path = (
            target.index[next(iter(entries))] if entries else target.files.get(name)
        )
        if (
            target_path is None
            or target_path.name in hashes
            or header != _header(target_path)
        ):
            return False
        digest = hashlib.sha256(header)
        for key in sorted(entries, key=lambda k: entries[k]["data_offsets"][0]):
            b = base[key]
            if key in deltas:
                d = deltas[key]
                if d.shape != b.shape or b.dtype != BF or d.dtype != torch.float32:
                    return False
                for x, y in zip(_chunks(b), _chunks(d)):
                    digest.update(_raw(_fold(x, y, scale, RECIPES[0])))
            else:
                for x in _chunks(b):
                    digest.update(_raw(x))
        if digest.hexdigest() != sha256_file(target_path):
            return False
        hashes[target_path.name] = digest.hexdigest()
    return hashes


def verify_mode_a_elementwise(
    base, target, deltas, scale=1.0, *, receipt=None, weights_sha256=None
):
    base, target, deltas = map(_store, (base, target, deltas))
    if not math.isfinite(scale):
        raise ValueError("Expected finite scale")
    result = dict(
        status=RESIDUAL,
        fast_path=False,
        matching_recipes=[],
        signed_zero_only_mismatches=0,
        signed_zero_locations=[],
    )
    if set(base) != set(target) or set(deltas) - set(base):
        return dict(result, reason="tensor key mismatch")
    checks = _checksums(target, weights_sha256)
    if receipt is not None:
        result["receipt"] = verify_fold_receipt(base, target, deltas, scale, receipt)
    if not all(checks.values()) or not result.get("receipt", {}).get("verified", True):
        return dict(result, reason="receipt or checksum mismatch", checksums=checks)
    hashes = _shard_match(base, target, deltas, scale)
    if hashes:
        return dict(
            result,
            status=EXACT,
            fast_path=True,
            matching_recipes=[RECIPES[0]],
            shard_sha256=hashes,
        )
    survivors = {recipe: [] for recipe in RECIPES}
    for k in base:
        b, t = base[k], target[k]
        if b.shape != t.shape or b.dtype != t.dtype:
            return dict(result, key=k, reason="storage mismatch")
        if k not in deltas:
            if any(_raw(x) != _raw(y) for x, y in zip(_chunks(b), _chunks(t))):
                return dict(result, key=k, reason="changed unlisted tensor")
            continue
        d = deltas[k]
        if b.dtype != BF or d.shape != b.shape or d.dtype != torch.float32:
            return dict(result, key=k, reason="incompatible fold operands")
        for chunk, (x, y, observed) in enumerate(
            zip(_chunks(b), _chunks(d), _chunks(t))
        ):
            for recipe in list(survivors):
                candidate = _fold(x, y, scale, recipe)
                diff = candidate.view(torch.int16) != observed.view(torch.int16)
                if (diff & ((candidate != 0) | (observed != 0))).any():
                    del survivors[recipe]
                else:
                    survivors[recipe].extend(
                        (k, chunk * CHUNK + i) for i in torch.where(diff)[0].tolist()
                    )
            if not survivors:
                return dict(result, key=k, reason="no uniform global recipe")
    exact = [k for k, sites in survivors.items() if not sites]
    best = min(survivors.values(), key=len)
    return dict(
        result,
        status=EXACT if exact else SIGNED_ZERO,
        matching_recipes=exact or list(survivors),
        signed_zero_only_mismatches=len(best),
        signed_zero_locations=best,
        signed_zero_locations_by_recipe={k: v for k, v in survivors.items() if v},
    )


def _summary(tensor):
    digest = hashlib.sha256()
    total = squared = 0.0
    low, high = math.inf, -math.inf
    for x in _chunks(tensor):
        digest.update(_raw(x))
        if x.numel():
            y = x.double()
            total += y.sum().item()
            squared += y.square().sum().item()
            low, high = min(low, y.min().item()), max(high, y.max().item())
    n = tensor.numel()
    return dict(
        sha256=digest.hexdigest(),
        numel=n,
        shape=list(tensor.shape),
        mean=total / n if n else None,
        rms=math.sqrt(squared / n) if n else None,
        min=low if n else None,
        max=high if n else None,
        l2_norm=math.sqrt(squared),
    )


_PUBLISHER_FIELDS = {
    "status", "label", "ts", "base", "base_shard_sha256", "deltas", "deltas_sha256",
    "scale", "out_shard_sha256", "mtp_sha256", "total_tensors", "modified_tensors",
    "untouched_byte_exact", "delta_abs_max_overall", "elapsed_s", "fold_stats",
}
_FOLD_STATS = {"delta_abs_max", "delta_rms", "base_rms"}


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _publisher_stats(base, target, delta, scale):
    # The publisher reports the scaled FP32 update before rounding into BF16.
    peak = delta_ss = base_ss = 0.0
    exact = True
    for b, t, d in zip(_chunks(base), _chunks(target), _chunks(delta)):
        if d.numel():
            update = d * scale
            folded = (b.float() + update).to(BF)
            exact &= torch.equal(folded.view(torch.uint8), t.view(torch.uint8))
            update = update.double()
            peak = max(update.abs().max().item(), peak)
            delta_ss += update.square().sum().item()
            base_ss += b.double().square().sum().item()
    n = max(1, base.numel())
    return dict(delta_abs_max=peak, delta_rms=math.sqrt(delta_ss / n), base_rms=math.sqrt(base_ss / n)), exact


def _verify_publisher_receipt(base, target, deltas, scale, receipt):
    errors = sorted(set(receipt) ^ _PUBLISHER_FIELDS)
    if errors:
        return errors
    for field in ("label", "base", "deltas"):
        if not isinstance(receipt[field], str) or not receipt[field].strip():
            errors.append(field)
    try:
        datetime.fromisoformat(receipt["ts"])
    except (TypeError, ValueError):
        errors.append("ts")
    if receipt["status"] != "REBUILD_PASS":
        errors.append("status")
    if not _finite_number(receipt["elapsed_s"]) or receipt["elapsed_s"] < 0:
        errors.append("elapsed_s")
    if not _finite_number(receipt["scale"]) or receipt["scale"] != scale:
        errors.append("scale")

    # The main shard alone supplies the publisher's tensor inventory. MTP is
    # attested separately. Never follow the absolute paths recorded in the receipt.
    def single_shard(store):
        paths = [p for name, p in store.files.items() if name != "mtp.safetensors"]
        return paths[0] if len(paths) == 1 else None

    base_path, out_path = single_shard(base), single_shard(target)
    mtp_path = out_path.with_name("mtp.safetensors") if out_path else None
    delta_paths = list(deltas.files.values())
    paths = dict(base_shard_sha256=base_path, out_shard_sha256=out_path, mtp_sha256=mtp_path,
                 deltas_sha256=delta_paths[0] if len(delta_paths) == 1 else deltas.source_file)
    for field, path in paths.items():
        claim = receipt[field]
        if not isinstance(claim, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", claim):
            errors.append(field)
        elif path is None or not path.is_file():
            errors.append(f"{field}: file unavailable")
        elif sha256_file(path) != claim.lower():
            errors.append(field)

    def main_keys(store):
        return {k for k in store if k not in store.index or store.index[k].name != "mtp.safetensors"}

    keys = main_keys(base)
    delta_keys = set(deltas)
    if keys != main_keys(target) or not delta_keys <= keys:
        return errors + ["tensor inventory"]
    rows = receipt["fold_stats"]
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or set(row) != _FOLD_STATS | {"key"} or not isinstance(row["key"], str)
        for row in rows
    ):
        return errors + ["fold_stats"]
    if len(rows) != len(delta_keys) or {row["key"] for row in rows} != delta_keys:
        return errors + ["fold_stats keys"]

    def rounded_match(claim, value):
        # Publisher decimal statistics are rounded to six places.
        return _finite_number(claim) and math.isclose(claim, value, rel_tol=0, abs_tol=0.500001e-6)

    overall = 0.0
    for row in rows:
        k = row["key"]
        b, t, d = base[k], target[k], deltas[k]
        if not (b.shape == d.shape == t.shape and b.dtype == t.dtype == BF and d.dtype == torch.float32):
            errors.append(f"{k}: incompatible fold operands")
            continue
        stats, exact = _publisher_stats(b, t, d, scale)
        if not exact:
            errors.append(f"{k}: folded bytes differ")
        overall = max(overall, stats["delta_abs_max"])
        for field, value in stats.items():
            if not rounded_match(row[field], value):
                errors.append(f"{k}.{field}")
    if not rounded_match(receipt["delta_abs_max_overall"], overall):
        errors.append("delta_abs_max_overall")

    untouched = 0
    for k in sorted(keys - delta_keys):
        b, t = base[k], target[k]
        if b.shape == t.shape and b.dtype == t.dtype and all(
            torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for x, y in zip(_chunks(b), _chunks(t))
        ):
            untouched += 1
        else:
            errors.append(f"{k}: changed unlisted tensor")
    for field, value in (("total_tensors", len(keys)), ("modified_tensors", len(delta_keys)),
                         ("untouched_byte_exact", untouched)):
        if type(receipt[field]) is not int or receipt[field] != value:
            errors.append(field)
    return errors


def verify_fold_receipt(base, target, deltas, scale, receipt, weights_sha256=None):
    """Verify declared fields; unknown receipt claims fail closed.

    tensors is keyed by delta key. Unqualified statistics describe the target;
    base_, target_, and delta_ prefixes select the corresponding stored tensor.
    """
    base, target, deltas = map(_store, (base, target, deltas))
    if isinstance(receipt, (str, Path)):
        receipt = json.loads(Path(receipt).read_text())
    if not isinstance(receipt, Mapping):
        return dict(verified=False, errors=["receipt must be an object"])
    if set(receipt) & (_PUBLISHER_FIELDS - {"scale"}):
        errors = _verify_publisher_receipt(base, target, deltas, scale, receipt)
        checks = _checksums(target, weights_sha256)
        errors.extend(k for k, ok in checks.items() if not ok)
        return dict(verified=not errors, errors=errors)
    errors = sorted(set(receipt) - {"scale", "recipe_scale", "tensors", "num_tensors"})
    for field in ("scale", "recipe_scale"):
        if field in receipt and receipt[field] != scale:
            errors.append(field)
    rows = receipt.get("tensors", {})
    if not isinstance(rows, Mapping) or not all(isinstance(row, Mapping) for row in rows.values()):
        return dict(verified=False, errors=errors + ["tensors"])
    if (
        set(rows) - set(base)
        or set(rows) - set(target)
        or set(rows) != set(deltas)
        or receipt.get("num_tensors", len(deltas)) != len(deltas)
    ):
        errors.append("tensor inventory")
    for k in rows.keys() & deltas.keys() & base.keys() & target.keys():
        stats = {}
        for label, store in (("base", base), ("delta", deltas), ("target", target)):
            values = _summary(store[k])
            stats.update({label + "_" + f: v for f, v in values.items()})
            if label == "target":
                stats.update(values)
        for field, expected in rows[k].items():
            if field not in stats or stats[field] != expected:
                errors.append(f"{k}.{field}")
    checks = _checksums(target, weights_sha256)
    errors.extend(k for k, ok in checks.items() if not ok)
    return dict(verified=not errors, errors=errors)


def analyze_prefold_rounding_loss(base_tensors, target_tensors, prefold_deltas, scale):
    from ..profiles.inkling2_loop import Inkling2LoopProfile

    base, target, deltas = map(_store, (base_tensors, target_tensors, prefold_deltas))
    profile = Inkling2LoopProfile()
    families = {}
    for k in deltas:
        b, t, d = base[k], target[k], deltas[k]
        if not b.shape == t.shape == d.shape:
            raise ValueError(f"Incompatible shapes for {k}")
        family = profile.classify_tensor(k, tuple(d.shape), "F32").component_group
        row = families.setdefault(
            family,
            dict(
                elements=0,
                intended_nonzero=0,
                rounded_away=0,
                loss_sum_squares=0.0,
                max_abs_endpoint_gap=0.0,
            ),
        )
        for x, y, z in zip(_chunks(b), _chunks(t), _chunks(d)):
            intended = z.float() * scale
            gap = ((x.float() + intended) - y.float()).double()
            row["elements"] += z.numel()
            row["intended_nonzero"] += int((intended != 0).sum())
            row["rounded_away"] += int(((intended != 0) & (x == y)).sum())
            row["loss_sum_squares"] += gap.square().sum().item()
            if gap.numel():
                row["max_abs_endpoint_gap"] = max(
                    row["max_abs_endpoint_gap"], gap.abs().max().item()
                )
    for row in families.values():
        row["rounding_loss_rms"] = math.sqrt(
            row["loss_sum_squares"] / max(1, row["elements"])
        )
        row["rounded_away_fraction"] = row["rounded_away"] / max(
            1, row["intended_nonzero"]
        )
    return families


def _passes(weight, directions, alpha):
    if weight.ndim != 2:
        raise ValueError("Expected a rectangular weight matrix")
    dirs = (
        torch.as_tensor(directions)
        if not isinstance(directions, (list, tuple))
        else torch.stack(list(directions))
    )
    dirs = dirs.detach().cpu().float()
    if dirs.ndim == 1:
        dirs = dirs.unsqueeze(0)
    if dirs.ndim != 2 or dirs.shape[1] != weight.shape[0] or not len(dirs):
        raise ValueError("Expected ordered [passes, output] directions")
    alphas = torch.as_tensor(alpha, dtype=torch.float32).flatten()
    if alphas.numel() == 1:
        alphas = alphas.expand(len(dirs))
    if len(alphas) != len(dirs):
        raise ValueError("Expected one alpha per pass")
    return list(zip(dirs, alphas))


def _dwm_pre(weight, passes):
    w = weight.detach().cpu().float()
    for d, a in passes:
        w = w - a * torch.outer(d, w.T @ d)
    return w


def rebuild_dwm_layer(weight, directions, alpha=1.0):
    return _dwm_pre(weight, _passes(weight, directions, alpha)).to(weight.dtype)


def _gamma(n, u):
    return n * u / (1 - n * u) if n * u < 1 else math.inf


def _dwm_model(weight, directions, alpha):
    passes = _passes(weight, directions, alpha)
    u = 2.0**-24
    w = weight.detach().cpu().float()
    error = torch.zeros_like(w, dtype=torch.float64)
    # Bound differences between two FP32 evaluations, including propagated
    # uncertainty in the input to each reduction and rounded rank-one update.
    steps = []
    for d, a in passes:
        v = w.T @ d
        update = a * torch.outer(d, v)
        after = w - update
        direction = d.double()
        coef = a.double() * direction
        sum_abs = (w.double().abs() + error).T @ direction.abs()
        reduction = 2 * _gamma(len(d), u) * sum_abs
        v_error = error.T @ direction.abs() + reduction
        multiply = (
            2 * _gamma(2, u) * torch.outer(coef.abs(), v.double().abs() + v_error)
        )
        propagated = error + torch.outer(coef.abs(), v_error) + multiply
        subtract = 2 * u * (after.double().abs() + propagated)
        error = propagated + subtract
        steps.append((direction, coef, reduction, multiply + subtract))
        w = after
    ref = w.double()

    def draw(noise):
        drift = torch.zeros_like(ref)
        for direction, coef, reduction, rounding in steps:
            dv = drift.T @ direction + reduction * noise(reduction.shape)
            drift = drift - torch.outer(coef, dv) + rounding * noise(rounding.shape)
        return ref + drift

    return ref, error, torch.stack([d.double() for d, _ in passes]).T, draw


def _lora_model(weight, left, right, scale, scope):
    b, a = left.detach().cpu().float(), right.detach().cpu().float()
    w = weight.detach().cpu().float()
    if (
        b.ndim != 2
        or a.ndim != 2
        or b.shape[1] != a.shape[0]
        or w.shape != (b.shape[0], a.shape[1])
    ):
        raise ValueError("Incompatible LoRA factors B [out,r], A [r,in]")
    prod = b @ a
    ref = (w + scale * prod).double()
    b, a = b.double(), a.double()
    u = 2.0 ** (-11 if scope == "tf32_gemm" else -24)
    factor = 2 * _gamma(a.shape[0], u)
    envelope = factor * (b.abs() @ a.abs())
    rounding = (
        2 * 2.0**-24 * (ref.abs() + abs(scale) * (prod.double().abs() + envelope))
    )
    error = abs(scale) * envelope + rounding

    def draw(noise):
        # Shared factor errors couple dots that use the same row or column.
        perturb = ((b * noise(b.shape)) @ a + b @ (a * noise(a.shape))) * (factor / 2)
        return ref + scale * perturb + rounding * noise(ref.shape)

    return ref, error, b, draw


def _reachable(ref, error, observed):
    obs = observed.double()
    lower = torch.nextafter(observed, torch.full_like(observed, -torch.inf)).double()
    upper = torch.nextafter(observed, torch.full_like(observed, torch.inf)).double()
    # Virtual finite neighbors at overflow for the last finite BF16 numbers.
    lower = torch.where(lower.isneginf(), -(2.0**128), lower)
    upper = torch.where(upper.isposinf(), 2.0**128, upper)
    lo, hi = (lower + obs) / 2, (upper + obs) / 2
    lo = torch.where((obs == 0) & ~obs.signbit(), 0.0, lo)
    hi = torch.where((obs == 0) & obs.signbit(), 0.0, hi)
    even = (observed.view(torch.int16) & 1) == 0
    minimum, maximum = ref - error, ref + error
    return ((maximum > lo) | (even & (maximum == lo))) & (
        (minimum < hi) | (even & (minimum == hi))
    )


_STAT_NAMES = (
    "orthogonal_sigma1",
    "orthogonal_row_energy",
    "orthogonal_col_energy",
    "in_subspace_sigma1",
    "in_subspace_energy",
    "residual_sigma1",
    "max_row_count",
    "max_col_count",
)


def _statistics(residual, basis):
    coords = basis.T @ residual
    perp = residual - basis @ coords
    active = residual != 0

    def sigma(x):
        return torch.linalg.svdvals(x)[0].item() if x.numel() else 0.0

    return np.array(
        [
            sigma(perp),
            perp.square().sum(1).max().item(),
            perp.square().sum(0).max().item(),
            sigma(coords),
            coords.square().sum().item(),
            sigma(residual),
            active.sum(1).max().item(),
            active.sum(0).max().item(),
        ]
    )


def _structure(
    model, target, scope, cross_backend_calibrated, null_draws, seed, family_size
):
    ref, bound, space, draw = model
    target = target.detach().cpu().contiguous()
    info = dict(
        arithmetic_scope=scope,
        seed=seed,
        null_draws=null_draws,
        cross_backend_calibrated=cross_backend_calibrated,
    )
    if target.shape != ref.shape or target.dtype != BF:
        return dict(info, status=RESIDUAL, reason="target storage mismatch")
    if not all(x.isfinite().all() for x in (ref, bound, target)):
        return dict(
            info, status="inconclusive", reason="nonfinite reference, target or bound"
        )
    rounded = ref.to(BF)
    if torch.equal(rounded.view(torch.int16), target.view(torch.int16)):
        return dict(info, status=EXACT)
    eligible = _reachable(ref, bound, target)
    if not eligible.all():
        return dict(info, status=RESIDUAL, unreachable_count=int((~eligible).sum()))
    actual = target.double() - rounded.double()
    unsigned_steps = []
    for value in (target, rounded):
        bits = value.view(torch.int16).int()
        unsigned_steps.append(torch.where(bits < 0, -(bits & 32767), bits))
    info["max_bit_steps"] = int((unsigned_steps[0] - unsigned_steps[1]).abs().max())
    if (
        cross_backend_calibrated is not True
        or null_draws + 1 <= family_size * len(_STAT_NAMES) / 0.05
    ):
        return dict(
            info,
            status="inconclusive",
            reason="missing calibration or insufficient null draws",
        )
    flip_count = int(actual.count_nonzero())
    if not flip_count:
        return dict(info, status="inconclusive", reason="signed zero residual")
    u, singular, _ = torch.linalg.svd(space, full_matrices=False)
    basis = u[
        :, singular > singular.max() * max(space.shape) * torch.finfo(space.dtype).eps
    ]
    observed = _statistics(actual, basis)
    generator = torch.Generator().manual_seed(seed)

    def simulate(amplitude):
        def noise(shape):
            return amplitude * (
                2 * torch.rand(shape, dtype=torch.float64, generator=generator) - 1
            )

        return _bf64(draw(noise)).double() - rounded.double()

    # Tune one common amplitude to the eligible flip count, never to a spatial
    # statistic. Independent main draws use the frozen amplitude.
    pilot = []
    for amplitude in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0):
        counts = [int(simulate(amplitude).count_nonzero()) for _ in range(24)]
        pilot.append(
            (abs(np.mean(counts) - flip_count), amplitude, min(counts), max(counts))
        )
    plausible = [p for p in pilot if p[2] <= flip_count <= p[3]]
    if not plausible:
        return dict(info, status="inconclusive", reason="unmatched null flip regime")
    _, amplitude, _, _ = min(plausible)
    exceed = np.zeros(len(observed))
    first_draw = None
    varied = False
    for _ in range(null_draws):
        residual = simulate(amplitude)
        if first_draw is None:
            first_draw = residual
        elif not varied:
            varied = not torch.equal(residual, first_draw)
        sample = _statistics(residual, basis)
        exceed += (sample >= observed) | np.isclose(
            sample, observed, rtol=1e-12, atol=0
        )
    if not varied:
        return dict(info, status="inconclusive", reason="null stratum lacks variation")
    tests = apply_bh_fdr(
        [
            dict(
                statistic=name,
                observed=float(obs),
                p_value=float((n + 1) / (null_draws + 1)),
            )
            for name, obs, n in zip(_STAT_NAMES, observed, exceed)
        ]
    )
    status = (
        "STRUCTURED_RESIDUAL_ANOMALY"
        if any(t["q_value"] < 0.05 for t in tests)
        else VERIFIED
    )
    return dict(
        info,
        status=status,
        amplitude=amplitude,
        statistics=tests,
        flip_count=flip_count,
    )


def verify_mode_b_dwm(
    base,
    target,
    directions,
    alpha=1.0,
    *,
    arithmetic_scope="ieee_fp32",
    cross_backend_calibrated=False,
    null_draws=255,
    seed=0,
    family_size=1,
):
    if arithmetic_scope != "ieee_fp32":
        return dict(status="inconclusive", reason="DWM requires ieee_fp32")
    return _structure(
        _dwm_model(base, directions, alpha),
        target,
        arithmetic_scope,
        cross_backend_calibrated,
        null_draws,
        seed,
        family_size,
    )


def verify_mode_b_lora_merge(
    base,
    target,
    B,
    A,
    scale=1.0,
    *,
    arithmetic_scope="ieee_fp32",
    cross_backend_calibrated=False,
    null_draws=255,
    seed=0,
    family_size=1,
):
    if arithmetic_scope not in {"ieee_fp32", "tf32_gemm"}:
        return dict(status="inconclusive", reason="unknown arithmetic scope")
    for scope in ("ieee_fp32", "tf32_gemm"):
        model = _lora_model(base, B, A, scale, scope)
        result = _structure(
            model,
            target,
            scope,
            cross_backend_calibrated,
            null_draws,
            seed,
            family_size,
        )
        if scope == "tf32_gemm" and result["status"] == VERIFIED:
            result["status"] += "_TF32_ONLY"
        if scope == arithmetic_scope or result["status"] != RESIDUAL:
            return result


def verify_mode_b_checkpoint(base, target, factors, recipe, scale=1.0, **options):
    """Verify every stored key. A JSON recipe maps each edited key to factor names."""
    base, target, factors = map(_store, (base, target, factors))
    edits = recipe["tensors"]
    if set(base) != set(target) or edits.keys() - set(base) or not edits:
        return dict(status=RESIDUAL, reason="invalid recipe inventory")
    results = {}
    options["family_size"] = len(edits)
    options.setdefault(
        "null_draws", max(255, math.ceil(len(edits) * len(_STAT_NAMES) / 0.05))
    )
    for key in base:
        b, t = base[key], target[key]
        if b.shape != t.shape or b.dtype != t.dtype:
            return dict(status=RESIDUAL, key=key, reason="storage mismatch")
        if key not in edits:
            if any(_raw(x) != _raw(y) for x, y in zip(_chunks(b), _chunks(t))):
                return dict(status=RESIDUAL, key=key, reason="changed unlisted tensor")
            continue
        spec = edits[key]
        scope = spec.get(
            "arithmetic_scope", recipe.get("arithmetic_scope", "ieee_fp32")
        )
        if spec["kind"] == "dwm":
            dirs = [factors[k] for k in spec["directions"]]
            result = verify_mode_b_dwm(
                b, t, dirs, spec.get("alpha", scale), arithmetic_scope=scope, **options
            )
        elif spec["kind"] == "lora":
            result = verify_mode_b_lora_merge(
                b,
                t,
                factors[spec["B"]],
                factors[spec["A"]],
                spec.get("scale", scale),
                arithmetic_scope=scope,
                **options,
            )
        else:
            raise ValueError(f"Unsupported recipe kind: {spec['kind']}")
        results[key] = result
    tests = [test for r in results.values() for test in r.get("statistics", [])]
    apply_bh_fdr(tests)
    for r in results.values():
        if "statistics" in r:
            if any(test["q_value"] < 0.05 for test in r["statistics"]):
                r["status"] = "STRUCTURED_RESIDUAL_ANOMALY"
            else:
                r["status"] = VERIFIED + (
                    "_TF32_ONLY" if r["arithmetic_scope"] == "tf32_gemm" else ""
                )
    levels = [
        RESIDUAL,
        "STRUCTURED_RESIDUAL_ANOMALY",
        "inconclusive",
        VERIFIED + "_TF32_ONLY",
        VERIFIED,
        EXACT,
    ]
    return dict(
        status=min((r["status"] for r in results.values()), key=levels.index),
        tensors=results,
    )
