"""CPU checkpoint inventory, streaming byte audit, and finite-value lattice statistics."""

import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .manifest import write_parquet_rows
from .non_tensor_diff import diff_non_tensor_files as diff_non_tensor_files
from .schemas import resolve_within

FLOAT_FORMATS = {
    torch.bfloat16: (7, -126, np.uint16),
    torch.float16: (10, -14, np.uint16),
    torch.float32: (23, -126, np.uint32),
}
CHUNK_ELEMENTS = 1 << 20


def checkpoint_index(directory):
    root = Path(directory)
    index = root / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        return {k: resolve_within(root, v) for k, v in mapping.items()}
    files = sorted(root.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors in {root}")
    mapping = {}
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if key in mapping:
                    raise ValueError(f"Duplicate tensor {key}")
                mapping[key] = path
    return mapping


def write_rows(path, rows):
    # Arrow infers fields from the first dictionary only.
    columns = dict.fromkeys(k for row in rows for k in row)
    write_parquet_rows(path, [columns | row for row in rows])


def _chunks(shape, prefix=()):
    if not shape or math.prod(shape) <= CHUNK_ELEMENTS:
        yield prefix + (slice(None),) * len(shape)
        return
    stride = math.prod(shape[1:])
    if stride > CHUNK_ELEMENTS:
        for i in range(shape[0]):
            yield from _chunks(shape[1:], prefix + (i,))
    else:
        step = max(1, CHUNK_ELEMENTS // stride)
        for i in range(0, shape[0], step):
            yield prefix + (slice(i, i + step),) + (slice(None),) * (len(shape) - 1)


def _bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class _Quantiles:
    """Exact order statistics across bounded sorted runs, including interpolation."""

    def __init__(self, directory, name):
        self.directory = Path(directory)
        self.name = name
        self.first = None
        self.paths = []
        self.n = 0

    def add(self, values):
        if not values.size:
            return
        run = np.sort(np.asarray(values, dtype=np.float64))
        self.n += run.size
        if self.first is None and not self.paths:
            self.first = run
            return
        if self.first is not None:
            self._spill(self.first)
            self.first = None
        self._spill(run)

    def _spill(self, run):
        path = self.directory / f"{self.name}-{len(self.paths)}.npy"
        np.save(path, run)
        self.paths.append(path)

    def values(self):
        if not self.n:
            return [None] * 3
        probs = [0.5, 0.9, 0.99]
        if self.first is not None:
            return np.quantile(self.first, probs).tolist()
        # All values are nonnegative finite doubles. Their bit patterns are ordered.
        positions = [(self.n - 1) * p for p in probs]
        ranks = sorted({i for x in positions for i in (math.floor(x), math.ceil(x))})

        def mapped(path):
            return np.load(path, mmap_mode="r", allow_pickle=False)

        upper = max(int(r[-1:].view(np.uint64)[0]) for r in map(mapped, self.paths))
        lo = np.zeros(len(ranks), dtype=np.uint64)
        hi = np.full_like(lo, upper)
        while np.any(lo < hi):
            mid = lo + (hi - lo) // 2
            counts = sum(
                r.searchsorted(mid.view(np.float64), side="right")
                for r in map(mapped, self.paths)
            )
            above = counts > np.asarray(ranks)
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid + 1)
        result = dict(zip(ranks, lo.view(np.float64)))
        return [
            float(result[int(x)] + (x % 1) * (result[math.ceil(x)] - result[int(x)]))
            for x in positions
        ]


def _numeric(tensor):
    # Extended precision on x86 Linux preserves adjacent uint64/int64 codes.
    if tensor.dtype in (torch.int64, torch.uint64):
        return tensor.reshape(-1).numpy().astype(np.longdouble)
    return tensor.double().reshape(-1).numpy()


class _Audit:
    def __init__(self, tmp):
        self.delta, self.steps, self.local = [
            _Quantiles(tmp, k) for k in ("d", "s", "l")
        ]
        self.n = self.invalid = self.zeros = self.zero_flips = self.small = 0
        self.counts = np.zeros(3, dtype=np.int64)
        self.max_step = 0
        self.base_ss = self.target_ss = self.delta_ss = self.maximum = 0.0
        self.fmt = None

    def add(self, a, b):
        x, y = _numeric(a), _numeric(b)
        finite = np.isfinite(x) & np.isfinite(y)
        self.invalid += int((~finite).sum())
        x, y = x[finite], y[finite]
        if not x.size:
            return
        d = np.abs(y - x).astype(np.float64, copy=False)
        self.n += x.size
        self.base_ss += np.square(x).sum()
        self.target_ss += np.square(y).sum()
        self.delta_ss += np.square(d).sum()
        self.maximum = max(self.maximum, float(d.max()))
        self.zeros += int((d == 0).sum())
        if a.dtype != b.dtype or a.dtype not in FLOAT_FORMATS:
            return
        self.fmt = FLOAT_FORMATS[a.dtype]
        mantissa, exponent, raw_dtype = self.fmt
        sign = 1 << (8 * np.dtype(raw_dtype).itemsize - 1)
        indices = []
        for t in (a, b):
            bits = np.frombuffer(_bytes(t), dtype=raw_dtype)[finite].astype(np.int64)
            indices.append(np.where(bits < sign, bits, -(bits ^ sign)))
        steps = np.abs(indices[1] - indices[0])
        self.zero_flips += int(
            ((x == 0) & (y == 0) & (np.signbit(x) != np.signbit(y))).sum()
        )
        self.max_step = max(self.max_step, int(steps.max()))
        self.counts += [(steps == i).sum() for i in range(3)]
        normal = np.abs(x) >= 2.0**exponent
        self.small += int((~normal).sum())
        self.local.add(np.ldexp(d[normal], mantissa + 1 - np.frexp(x[normal])[1]))
        self.delta.add(d)
        self.steps.add(steps)

    def finish(self):
        rms = math.sqrt(self.base_ss / self.n) if self.n else None
        out = dict(
            rms_base=rms,
            max_abs_delta=self.maximum,
            l2_norm_delta=math.sqrt(self.delta_ss),
            rel_frob=math.sqrt(self.delta_ss / self.base_ss) if self.base_ss else None,
            nonfinite_pair_count=self.invalid,
        )
        if not self.fmt:
            return out
        mantissa, exponent, _ = self.fmt

        def ulp(value):
            return (
                2.0 ** max(exponent - mantissa, math.floor(math.log2(value)) - mantissa)
                if value
                else None
            )

        base_unit = ulp(rms)
        target_unit = ulp(math.sqrt(self.target_ss / self.n))
        out.update(
            rms_ulp=base_unit,
            rms_ulp_status="ok" if rms else "zero_base_tensor",
            bit_steps_max=self.max_step,
            signed_zero_only_flips=self.zero_flips,
            zero_or_subnormal_count=self.small,
            exact_zero_rounding_frac=self.zeros / self.n,
        )
        for i, count in enumerate(self.counts):
            out[f"bit_steps_frac_{i}"] = float(count / self.n)
        out["bit_steps_frac_ge3"] = float((self.n - self.counts.sum()) / self.n)
        for p, step, d, local in zip(
            (50, 90, 99), self.steps.values(), self.delta.values(), self.local.values()
        ):
            out[f"bit_steps_p{p}"] = step
            out[f"delta_over_rms_ulp_p{p}"] = d / base_unit if base_unit else None
            out[f"delta_over_target_rms_ulp_p{p}"] = (
                d / target_unit if target_unit else None
            )
            out[f"delta_over_element_ulp_p{p}"] = local
        return out


def compute_bit_step_and_ulp_stats(base, target):
    if (
        base.shape != target.shape
        or base.dtype != target.dtype
        or base.dtype not in FLOAT_FORMATS
    ):
        raise ValueError("Expected matching BF16, FP16 or FP32 tensors")
    with tempfile.TemporaryDirectory() as tmp:
        audit = _Audit(tmp)
        for idx in _chunks(base.shape):
            audit.add(base[idx].detach().cpu(), target[idx].detach().cpu())
        return audit.finish()


def _read(path, key, idx):
    # Reopen each tile so mmap pages from previous tiles can be released.
    with safe_open(path, framework="pt", device="cpu") as shard:
        tile = shard.get_slice(key)[idx] if idx else shard.get_tensor(key)
        return tile.clone()


def _metadata(path, key):
    with safe_open(path, framework="pt", device="cpu") as shard:
        view = shard.get_slice(key)
        return tuple(view.get_shape()), view.get_dtype()


def _digest(path, key, shape):
    digest = hashlib.sha256()
    for idx in _chunks(shape):
        digest.update(_bytes(_read(path, key, idx)))
    return digest.hexdigest()


def _compare(paths, key, shape, fixed=None):
    remaining = list(shape)
    if fixed is not None:
        del remaining[fixed[0]]
    hashes = [hashlib.sha256(), hashlib.sha256()]
    equal = True
    with tempfile.TemporaryDirectory() as tmp:
        audit = _Audit(tmp)
        for idx in _chunks(remaining):
            if fixed is not None:
                axis, i = fixed
                idx = idx[:axis] + (i,) + idx[axis:]
            a, b = [_read(path, key, idx) for path in paths]
            for h, t in zip(hashes, (a, b)):
                h.update(_bytes(t))
            equal &= np.array_equal(_numeric(a), _numeric(b))
            audit.add(a, b)
        stats = audit.finish()
    return dict(
        base_sha256=hashes[0].hexdigest(), target_sha256=hashes[1].hexdigest(), **stats
    ), equal


def _packed_noise(row, indices, module):
    """Evaluate packed deltas in weight units, with per-block rounding envelopes."""
    key = row["key"]
    prefix = module + "." if module else ""
    scale_key = prefix + "weight_scale"
    if not all(scale_key in index for index in indices):
        return {}
    fp4 = row["target_dtype"] == "U8"
    if fp4 and not all(prefix + "weight_scale_2" in index for index in indices):
        return {}
    shape = row["target_shape"]
    if len(shape) != 2 or not math.prod(shape):
        return {}
    rows, cols = shape
    scales = [_metadata(index[scale_key], scale_key)[0] for index in indices]
    outer = [
        float(_read(index[prefix + "weight_scale_2"], prefix + "weight_scale_2", ()))
        if fp4
        else 1.0
        for index in indices
    ]
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    lut = torch.cat((lut, -lut))
    within = True
    max_floor = delta_ss = base_ss = max_delta = 0.0
    # FP4 scale blocks cover eight packed bytes (sixteen weights).
    block = 8 if fp4 else 1
    for r in range(0, rows, max(1, CHUNK_ELEMENTS // cols)):
        ri = slice(r, min(rows, r + max(1, CHUNK_ELEMENTS // cols)))
        for c in range(0, cols, max(block, CHUNK_ELEMENTS // block * block)):
            ci = slice(c, min(cols, c + max(block, CHUNK_ELEMENTS // block * block)))
            decoded, codes, steps, spacing = [], [], [], []
            for index, scale_shape, multiplier in zip(indices, scales, outer):
                packed = _read(index[key], key, (ri, ci))
                col_block = slice(ci.start // block, (ci.stop + block - 1) // block)
                dimensions = list(zip(scale_shape[::-1], (col_block, ri)))
                idx = tuple(
                    slice(None) if size == 1 else cut
                    for size, cut in reversed(dimensions)
                )
                step = _read(index[scale_key], scale_key, idx).double() * multiplier
                if fp4:
                    raw = (
                        torch.stack((packed & 15, packed >> 4), dim=-1)
                        .flatten(-2)
                        .long()
                    )
                    code = lut[raw].double()
                    step = step.repeat_interleave(16, dim=-1)
                    gap = torch.where(
                        code.abs() < 2, 0.5, torch.where(code.abs() < 4, 1.0, 2.0)
                    )
                else:
                    code = packed.double()
                    bits = 3 if packed.dtype == torch.float8_e4m3fn else 2
                    info = torch.finfo(packed.dtype)
                    gap = torch.exp2(
                        torch.floor(torch.log2(code.abs().clamp_min(info.tiny))) - bits
                    )
                decoded.append(code * step)
                steps.append(step)
                codes.append(code)
                spacing.append(step.abs() * gap)
            change = (decoded[1] - decoded[0]).abs()
            floor = (spacing[0] + spacing[1]) / 2 + codes[0].abs() * (
                steps[1] - steps[0]
            ).abs()
            within &= bool((change <= floor).all())
            max_floor = max(max_floor, floor.max().item())
            max_delta = max(max_delta, change.max().item())
            delta_ss += change.square().sum().item()
            base_ss += decoded[0].square().sum().item()
    return dict(
        quant_noise_floor=max_floor,
        sub_noise_floor=within,
        dequantized_max_abs_delta=max_delta,
        dequantized_rel_frob=math.sqrt(delta_ss / base_ss) if base_ss else None,
    )


def detect_requantization_noise_floor(rows, indices=None):
    """Annotate module-local weight deltas using observed scale RMS as a step proxy."""
    floors = {}
    warnings = []
    for r in rows:
        if not r["is_quant_scale"] or r["status"] != "modified":
            continue
        module = r["key"].rpartition(".")[0]
        warnings.append(
            f"{r['key']}: changed quantization scale; possible independent re-quantization"
        )
        if r["key"].endswith("input_scale"):
            continue
        step = r.get("rms_base") or 0.0
        shift = r["max_abs_delta"]
        floors[module] = max(floors.get(module, 0.0), step / 2 + shift)
    for r in rows:
        floor = floors.get(r["key"].rpartition(".")[0])
        is_weight = r["key"].rsplit(".", 1)[-1] in {
            "weight",
            "qweight",
            "packed_weight",
            "weight_packed",
        }
        r["quant_noise_floor"] = floor if is_weight else None
        rms = r.get("rms_base")
        r["sub_noise_floor"] = bool(
            is_weight
            and floor
            and r["status"] == "modified"
            and r["max_abs_delta"] <= floor
            and (not rms or r["rel_frob"] <= floor / rms)
        )
        if (
            is_weight
            and floor
            and r.get("target_dtype") in {"F8_E4M3", "F8_E5M2", "U8", "I32"}
        ):
            r.update(quant_noise_floor=None, sub_noise_floor=False)
            if (
                indices
                and r["status"] in {"modified", "byte_identical"}
                and r["target_dtype"] != "I32"
            ):
                r.update(_packed_noise(r, indices, r["key"].rpartition(".")[0]))
    return warnings


def stream_tensor_diff(base_dir, target_dir, profile, session_dir):
    """Write static artifacts and return tensor_rows, slice_rows, and certificate warnings."""
    base, target = map(checkpoint_index, (base_dir, target_dir))
    rows, slices = [], []
    for key in sorted(base.keys() | target.keys()):
        paths = (base.get(key), target.get(key))
        metadata = [_metadata(p, key) if p else None for p in paths]
        shape, dtype = metadata[1] or metadata[0]
        meta = profile.classify_tensor(key, shape, dtype)
        row = dict(
            key=key,
            component_group=meta.component_group,
            physical_layer=meta.physical_layer,
            is_quant_scale=meta.is_quant_scale
            or key.endswith(("_scale", "_scale_2", "_amax", "input_scale")),
        )
        for side, md in zip(("base", "target"), metadata):
            row[f"{side}_shape"], row[f"{side}_dtype"] = md or (None, None)
        spec = profile.slice_audit_spec(key, shape)
        if None in paths or metadata[0][0] != metadata[1][0]:
            status = (
                "removed"
                if not paths[1]
                else "added"
                if not paths[0]
                else "shape_or_dtype_mismatch"
            )
            for side, path, md in zip(("base", "target"), paths, metadata):
                if path:
                    row[f"{side}_sha256"] = _digest(path, key, md[0])
        else:
            for side, path in zip(("base", "target"), paths):
                row[f"{side}_sha256"] = _digest(path, key, shape)
            if (
                metadata[0] == metadata[1]
                and row["base_sha256"] == row["target_sha256"]
            ):
                row.update(max_abs_delta=0.0, l2_norm_delta=0.0, rel_frob=0.0)
                status = "byte_identical"
            else:
                stats, equal = _compare(paths, key, shape)
                row.update(stats)
                if equal:
                    status = "value_identical_reencoded"
                elif metadata[0] != metadata[1]:
                    status = "shape_or_dtype_mismatch"
                else:
                    status = "modified"
            if spec and status != "shape_or_dtype_mismatch":
                axis = spec.axis % len(shape)
                if spec.count != shape[axis]:
                    raise ValueError(f"Invalid slice count for {key}")
                for i in range(spec.count):
                    item = dict(
                        key=key,
                        slice_index=i,
                        axis=axis,
                        label=f"{spec.label_prefix}_{i}",
                        untouched=True,
                        max_abs_delta=0.0,
                        frob_delta=0.0,
                    )
                    if status != "byte_identical":
                        detail, _ = _compare(paths, key, shape, (axis, i))
                        item.update(
                            base_sha256=detail["base_sha256"],
                            target_sha256=detail["target_sha256"],
                            untouched=detail["base_sha256"] == detail["target_sha256"],
                            max_abs_delta=detail["max_abs_delta"],
                            frob_delta=detail["l2_norm_delta"],
                        )
                    slices.append(item)
        rows.append(row | {"status": status})
    warnings = detect_requantization_noise_floor(rows, (base, target))
    static = Path(session_dir) / "static"
    write_rows(static / "tensor_diff.parquet", rows)
    write_rows(static / "slice_audit.parquet", slices)
    return dict(tensor_rows=rows, slice_rows=slices, warnings=warnings)
