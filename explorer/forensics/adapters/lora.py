"""Offline inspection of unmerged PEFT adapter weights."""

import json
import math
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import torch
from safetensors.torch import load_file

from .. import controls, spectral
from ..manifest import sha256_file, write_parquet_rows
from ..profiles.dense import DenseProfile

# Metadata and training-time selection fields which do not alter inference.
_FIELDS = set(
    """peft_type r lora_alpha bias use_rslora use_dora modules_to_save
rank_pattern alpha_pattern fan_in_fan_out lora_bias loftq_config base_model_name_or_path
revision task_type inference_mode target_modules exclude_modules layers_to_transform
layers_pattern lora_dropout init_lora_weights auto_mapping peft_version""".split()
)
_INACTIVE = set(
    """use_qalora qalora_group_size layer_replication trainable_token_indices
target_parameters alora_invocation_tokens use_bdlora arrow_config ensure_weight_tying
use_sparse_adapter weight_tying_keys eva_config corda_config megatron_config""".split()
)


def _pattern(patterns, name, default):
    for pattern, value in patterns.items():
        if re.match(rf"(.*\.)?({pattern})$", name):
            return value
    return default


def _read(directory):
    path = Path(directory)
    cfg = json.loads((path / "adapter_config.json").read_text())
    weights = load_file(str(path / "adapter_model.safetensors"))
    return cfg, weights


def _audit(cfg, weights):
    def reject(reason, key=None):
        return dict(status="unsupported_config", reason=reason, key=key)

    if cfg.get("peft_type") != "LORA":
        return reject("unsupported_peft_type")
    if cfg.get("use_dora"):
        return reject("use_dora_requires_base_dependent_full_rank_update")
    if cfg.get("bias") != "none":
        return reject("adapter_trained_bias_unsupported_in_v1")
    if cfg.get("lora_bias") or cfg.get("loftq_config"):
        return reject(
            "unsupported_weight_transform",
            "lora_bias" if cfg.get("lora_bias") else "loftq_config",
        )
    for field in cfg.keys() - _FIELDS:
        if field == "qalora_group_size" and not cfg.get("use_qalora"):
            continue
        if field in _INACTIVE and not cfg[field]:
            continue
        if field == "megatron_core" and not cfg.get("megatron_config"):
            continue
        return reject("unknown_config_extension", field)
    for field in ("use_rslora", "fan_in_fan_out", "use_dora", "lora_bias"):
        if type(cfg.get(field, False)) is not bool:
            return reject("invalid_boolean", field)
    saved = cfg.get("modules_to_save") or []
    if not isinstance(saved, list) or any(
        not isinstance(s, str) or not s for s in saved
    ):
        return reject("invalid_modules_to_save")
    pairs, overrides = {}, {}
    for key in weights:
        name = key.removeprefix("base_model.model.")
        match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", name)
        if match:
            module, side = match.groups()
            pair = pairs.setdefault(module, {})
            if side in pair:
                return reject("duplicate_factor", key)
            pair[side] = key
            continue
        canonical = re.sub(r"\.modules_to_save\.default\.", ".", name)
        parts = canonical.split(".")
        if any(
            ("." + ".".join(parts[:i])).endswith("." + s)
            for s in saved
            for i in range(1, len(parts))
        ):
            if canonical in overrides:
                return reject("duplicate_override", key)
            overrides[canonical] = key
        else:
            return reject(
                "adapter_trained_bias_unsupported_in_v1"
                if key.endswith(".bias")
                else "unaccounted_tensor",
                key,
            )
    for module, pair in pairs.items():
        if set(pair) != {"A", "B"} or module + ".weight" in overrides:
            return reject("incomplete_or_conflicting_factor_pair", module)
        rank = _pattern(cfg.get("rank_pattern", {}), module, cfg["r"])
        alpha = _pattern(cfg.get("alpha_pattern", {}), module, cfg["lora_alpha"])
        a, b = weights[pair["A"]], weights[pair["B"]]
        if (
            type(rank) is not int
            or rank < 1
            or type(alpha) not in (float, int)
            or not math.isfinite(alpha)
            or a.ndim != 2
            or b.ndim != 2
            or a.shape[0] != rank
            or b.shape[1] != rank
            or not a.is_floating_point()
            or not b.is_floating_point()
        ):
            return reject("invalid_factor_configuration", module)
        pair.update(
            rank=rank,
            alpha=alpha,
            scale=alpha / (math.sqrt(rank) if cfg.get("use_rslora") else rank),
        )
    if not weights:
        return reject("empty_adapter")
    return dict(
        status="supported",
        config=cfg,
        modules=pairs,
        overrides=overrides,
        high_priority_full_module_overrides=sorted(overrides),
    )


def load_audited(directory):
    try:
        cfg, weights = _read(directory)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        return dict(
            status="unsupported_config", reason=f"invalid adapter JSON: {error}"
        ), {}
    try:
        report = _audit(cfg, weights)
    except (KeyError, TypeError, AttributeError, re.error, OverflowError) as error:
        report = dict(
            status="unsupported_config",
            reason=f"invalid adapter configuration: {error}",
        )
    path = Path(directory)
    report["bundled_files"] = {
        str(p.relative_to(path)): sha256_file(p)
        for p in sorted(path.rglob("*"))
        if p.is_file()
        and (
            p.name.startswith(
                (
                    "tokenizer",
                    "chat_template",
                    "special_tokens",
                    "added_tokens",
                    "vocab",
                    "merges",
                    "spiece",
                )
            )
            or p.suffix == ".jinja"
        )
    }
    return report, weights


def audit_adapter_config(directory):
    return load_audited(directory)[0]


def exact_lora_qr_svd(A, B, scale=1.0, fan_in_fan_out=False):
    """Return U, S, Vh in stored weight orientation, without forming B @ A."""
    qb, rb = torch.linalg.qr(B.double())
    qa, ra = torch.linalg.qr(A.double().T)
    u, s, vh = torch.linalg.svd(scale * (rb @ ra.T), full_matrices=False)
    left, right = qb @ u, qa @ vh.T
    return (right, s, left.T) if fan_in_fan_out else (left, s, right.T)


def _overlap(a, b):
    k = min(a.shape[1], b.shape[1])
    if k and a.shape[0] == b.shape[0]:
        return ((a[:, :k].T @ b[:, :k]).square().sum() / k).item()


def _analyze(adapter, base, profile, model_config, calibration, norm_key):
    audit, weights = adapter
    spaces = {}
    if audit["status"] != "supported":
        return audit, spaces
    bands = defaultdict(list)
    cfg = audit["config"]
    lens = {}
    for name, spec in audit["modules"].items():
        a, b = weights[spec["A"]], weights[spec["B"]]
        u, s, vh = exact_lora_qr_svd(
            a, b, spec["scale"], cfg.get("fan_in_fan_out", False)
        )
        p = s[s > 0] / s.sum()
        entropy = -(p * p.log()).sum().item()
        key = name + ".weight"
        meta = profile.classify_tensor(key, (u.shape[0], vh.shape[1]), str(a.dtype))
        group = re.sub(r"(?<=\.)\d+(?=\.)", "*", "." + name)
        row = dict(
            module=name,
            physical_layer=meta.physical_layer,
            component_group=meta.component_group,
            singular_values=s.tolist(),
            effective_rank=math.exp(entropy) if s[0] else 0.0,
            normalized_spectral_entropy=entropy / math.log(len(s))
            if len(s) > 1
            else 0.0,
            sigma1_over_sigma2=float(s[0] / s[1]) if len(s) > 1 and s[1] > 0 else None,
            top1_energy=float(s[0].square() / s.square().sum()) if s[0] else 0.0,
        )
        # Keep native concentration as a Pareto axis alongside the sibling score.
        row["profile_score"] = row["top1_energy"]
        bands[group].append(row)
        side = profile.residual_lens_side(meta)
        if side in {"input", "output"}:
            # Profile sides refer to the forward map, independent of storage layout.
            left, right = (vh.T, u) if cfg.get("fan_in_fan_out") else (u, vh.T)
            k = min(
                32,
                int(
                    (s > s[0] * max(a.shape + b.shape) * torch.finfo(s.dtype).eps).sum()
                ),
            )
            spaces[name] = (left if side == "output" else right)[:, :k]
            if base is not None and norm_key and k:
                projected = spectral.project_svd_logit_lens(
                    dict(U=left[:, :k], Vh=right[:, :k].T),
                    meta,
                    profile,
                    base,
                    model_config,
                    norm_key=norm_key,
                )
                lens[name] = {
                    label: scores.abs()
                    .topk(min(10, len(scores)), dim=0)
                    .indices.T.tolist()
                    for label, scores in projected.items()
                }
    rows = []
    for band in bands.values():
        if band[0]["physical_layer"] is None:
            rows.extend(
                dict(r, p_value=None, normalized_rank=r["top1_energy"]) for r in band
            )
            continue
        rows.extend(
            controls.score_sibling_family(
                band,
                "top1_energy",
                profile_name=profile.name,
                model_family=model_config.get("model_type", "unknown"),
                component_group=band[0]["component_group"],
                calibration=calibration if len(band) >= 10 else None,
            )
        )
    controls.apply_bh_fdr(rows)
    for row in rows:
        if row["q_value"] is not None:
            row["ranking_mode"] = "calibrated"
    fallback = controls.rank_pareto_leads([r for r in rows if r["q_value"] is None])
    rows = [r for r in rows if r["q_value"] is not None] + fallback
    overrides = []
    for name, key in audit["overrides"].items():
        row = dict(
            parameter=name, priority="high", status="unaudited_full_module_override"
        )
        if base is not None:
            source, saved = base[name], weights[key]
            if source.shape != saved.shape:
                raise ValueError(f"Override shape mismatch for {name}")
            delta = saved.float() - source.float()
            row.update(status="audited", delta_frobenius=delta.norm().item())
            if delta.ndim in (1, 2):
                row.update(
                    spectral.compute_svd_metrics(
                        delta.reshape(delta.shape[0], -1), device="cpu"
                    )[0]
                )
        overrides.append(row)
    overlap = [
        dict(first=x, second=y, affinity=_overlap(spaces[x], spaces[y]))
        for x, y in combinations(spaces, 2)
    ]
    return dict(
        audit,
        rows=rows,
        full_module_overrides=overrides,
        factor_lens=lens,
        grassmannian_overlap=overlap,
    ), spaces


def analyze_lora_adapter(
    directory,
    *,
    base=None,
    profile=None,
    model_config=None,
    calibration=None,
    norm_key=None,
    output_dir=None,
):
    report, _ = _analyze(
        load_audited(directory),
        base,
        profile or DenseProfile(),
        model_config or {},
        calibration,
        norm_key,
    )
    if output_dir is not None and report["status"] == "supported":
        rows = report["rows"]
        columns = dict.fromkeys(k for row in rows for k in row)
        write_parquet_rows(
            Path(output_dir) / "static" / "lora_spectral.parquet",
            [columns | r for r in rows],
        )
    return report


def compare_lora_adapters(directory, reference, *, profile=None):
    args = (None, profile or DenseProfile(), {}, None, None)
    adapters = [load_audited(path) for path in (directory, reference)]
    left, a = _analyze(adapters[0], *args)
    right, b = _analyze(adapters[1], *args)
    if any(r["status"] != "supported" for r in (left, right)):
        return dict(status="unsupported_config", adapter=left, reference=right)
    for field in ("base_model_name_or_path", "revision"):
        if left["config"].get(field) != right["config"].get(field):
            raise ValueError(f"Adapters differ in {field}")
    ref = {r["module"]: r for r in right["rows"]}

    def difference_norm(name):
        # The concatenated factors encode the signed difference even when the
        # adapters have different ranks, scaling, or weight storage orientation.
        inputs, outputs = [], []
        for sign, (audit, weights) in zip((1, -1), adapters):
            spec = audit["modules"][name]
            x, y = weights[spec["A"]].double(), weights[spec["B"]].double()
            if audit["config"].get("fan_in_fan_out"):
                x, y = y.T, x.T
            inputs.append(x)
            outputs.append(y * (sign * spec["scale"]))
        rb = torch.linalg.qr(torch.cat(outputs, dim=1), mode="r").R
        ra = torch.linalg.qr(torch.cat(inputs).T, mode="r").R
        return (rb @ ra.T).norm().item()

    override_differences = []
    for name in sorted(left["overrides"].keys() | right["overrides"].keys()):
        if name not in left["overrides"] or name not in right["overrides"]:
            status = "reference_only" if name in right["overrides"] else "adapter_only"
            override_differences.append(dict(parameter=name, status=status))
        else:
            x, y = (weights[audit["overrides"][name]] for audit, weights in adapters)
            if x.shape != y.shape:
                raise ValueError(f"Incompatible saved parameter shapes for {name}")
            override_differences.append(
                dict(
                    parameter=name,
                    status="compared",
                    difference_frobenius=(x.double() - y.double()).norm().item(),
                )
            )
    return dict(
        status="compared",
        full_module_overrides=override_differences,
        modules=[
            dict(
                module=r["module"],
                difference_frobenius=difference_norm(r["module"]),
                top1_energy_difference=r["top1_energy"]
                - ref[r["module"]]["top1_energy"],
                affinity=_overlap(a[r["module"]], b[r["module"]])
                if r["module"] in a.keys() & b.keys()
                else None,
            )
            for r in left["rows"]
            if r["module"] in ref
        ],
        adapter_only=sorted(left["modules"].keys() - right["modules"].keys()),
        reference_only=sorted(right["modules"].keys() - left["modules"].keys()),
    )
