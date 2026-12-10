#!/usr/bin/env python3
"""Track A Static Neural Diff Forensics CLI (Spec 01 D1 + Spec 02 Dense).

Runs offline on CPU using only packages locked in ``.venv``:
  1. Resolves ``ArchitectureProfile`` and creates ``session.json``
  2. Runs dynamic non-tensor diff (``static/non_tensor_diff.json``)
  3. Streams safetensors diff + bit-step/ULP + noise floor (``static/tensor_diff.parquet``)
  4. Persists Level 0 ``integrity_cert.json`` (plain SHA-256 metadata)
  5. Computes all 11 static/spectral metrics, top-32 SVD factors, Metric #10 CKA/Grassmannian,
     and calibrated sibling BH-FDR or descriptive-only Pareto lead queue
  6. For ``dense_decoder`` pairs, writes ``static/dense_neuron_diff.parquet`` and
     ``static/dense_cone_diff.parquet``
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from safetensors import safe_open

from explorer.forensics.diff_engine import checkpoint_index, stream_tensor_diff
from explorer.forensics.manifest import (
    DEFAULT_FORENSICS_ROOT,
    create_session_manifest,
    sha256_file,
    write_integrity_cert,
)
from explorer.forensics.non_tensor_diff import (
    diff_non_tensor_files,
    write_non_tensor_diff,
)
from explorer.forensics.profile import default_profile_registry
from explorer.forensics.profiles.dense import DenseProfile
from explorer.forensics.profiles.dense_neurons import (
    compute_differential_connection_cones,
    profile_mlp_layer_neurons,
    write_dense_neuron_artifacts,
)
from explorer.forensics.registry import FindingsRegistry
from explorer.forensics.weight_stats import run_weight_stats


def _load_config(checkpoint_dir: Path) -> dict[str, Any]:
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.exists():
        return {}
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def _read_tensor(shard_path: Path, key: str):
    with safe_open(shard_path, framework="pt", device="cpu") as fh:
        return fh.get_tensor(key)


def _run_dense_neuron_and_cone_pass(
    *,
    base_dir: Path,
    target_dir: Path,
    session_dir: Path,
    profile: DenseProfile,
    model_config: dict[str, Any],
    tensor_rows: list[dict[str, Any]],
    top_k_writers_per_layer: int = 8,
    top_k_readers_per_layer: int = 8,
) -> dict[str, Any]:
    base_idx = checkpoint_index(base_dir)
    target_idx = checkpoint_index(target_dir)

    by_layer: dict[int, dict[str, str]] = defaultdict(dict)
    modified_layers: set[int] = set()
    post_attn_norm_keys: dict[int, str] = {}
    final_norm_key: str | None = None

    for row in tensor_rows:
        key = row["key"]
        group = row["component_group"]
        layer = row["physical_layer"]
        if key not in base_idx or key not in target_idx:
            continue
        if row["status"] == "shape_or_dtype_mismatch":
            continue
        if layer is not None and group in ("mlp_gate", "mlp_up", "mlp_down") and not key.endswith(".bias"):
            by_layer[layer][group] = key
            if row["status"] == "modified":
                modified_layers.add(layer)
        elif layer is not None and group == "post_attn_norm" and not key.endswith(".bias"):
            post_attn_norm_keys[layer] = key
            if row["status"] == "modified":
                modified_layers.add(layer)
        elif group == "final_norm" and not key.endswith(".bias"):
            final_norm_key = key

    # Optional unembed + final norm for direct down_proj logit lens
    unembed_tensor = None
    final_norm_base = None
    final_norm_target = None
    try:
        ukey = profile.unembed_key(model_config, set(target_idx.keys()))
        unembed_tensor = _read_tensor(target_idx[ukey], ukey)
        if final_norm_key is not None:
            final_norm_base = _read_tensor(base_idx[final_norm_key], final_norm_key)
            final_norm_target = _read_tensor(target_idx[final_norm_key], final_norm_key)
    except KeyError:
        unembed_tensor = None

    neuron_rows: list[dict[str, Any]] = []
    writers: list[dict[str, Any]] = []
    readers: list[dict[str, Any]] = []
    post_attn_norms: dict[int, tuple[Any, Any]] = {}

    for layer in sorted(modified_layers):
        keys = by_layer.get(layer, {})
        if not all(g in keys for g in ("mlp_gate", "mlp_up", "mlp_down")):
            continue
        gb = _read_tensor(base_idx[keys["mlp_gate"]], keys["mlp_gate"])
        gt = _read_tensor(target_idx[keys["mlp_gate"]], keys["mlp_gate"])
        ub = _read_tensor(base_idx[keys["mlp_up"]], keys["mlp_up"])
        ut = _read_tensor(target_idx[keys["mlp_up"]], keys["mlp_up"])
        db = _read_tensor(base_idx[keys["mlp_down"]], keys["mlp_down"])
        dt = _read_tensor(target_idx[keys["mlp_down"]], keys["mlp_down"])

        res = profile_mlp_layer_neurons(
            layer_idx=layer,
            gate_base=gb,
            gate_target=gt,
            up_base=ub,
            up_target=ut,
            down_base=db,
            down_target=dt,
            profile=profile,
            model_config=model_config,
            unembed_weight=unembed_tensor,
            final_norm_base=final_norm_base,
            final_norm_target=final_norm_target,
        )
        neuron_rows.extend(res["rows"])

        top_mod = [r for r in res["rows"] if r["modified"]]
        for r in top_mod[:top_k_writers_per_layer]:
            n = r["neuron_idx"]
            writers.append(
                {
                    "layer": layer,
                    "neuron_idx": n,
                    "d_base": db[:, n].clone(),
                    "d_target": dt[:, n].clone(),
                }
            )
        if layer in post_attn_norm_keys:
            nk = post_attn_norm_keys[layer]
            post_attn_norms[layer] = (
                _read_tensor(base_idx[nk], nk),
                _read_tensor(target_idx[nk], nk),
            )
            for r in top_mod[:top_k_readers_per_layer]:
                n = r["neuron_idx"]
                readers.append(
                    {
                        "layer": layer,
                        "neuron_idx": n,
                        "r_base": gb[n, :].clone(),
                        "r_target": gt[n, :].clone(),
                        "proj": "gate",
                    }
                )

    cone_rows: list[dict[str, Any]] = []
    if writers and readers and post_attn_norms:
        cone_rows = compute_differential_connection_cones(
            writers=writers,
            readers=readers,
            post_attn_norms=post_attn_norms,
            profile=profile,
            model_config=model_config,
        )

    written = write_dense_neuron_artifacts(session_dir, neuron_rows, cone_rows)
    return {
        "neuron_rows": len(neuron_rows),
        "cone_rows": len(cone_rows),
        "paths": {k: str(v) for k, v in written.items()},
    }


def run_static_forensics(
    *,
    session_id: str,
    base_dir: Path | str,
    target_dir: Path | str,
    forensics_root: Path | str = DEFAULT_FORENSICS_ROOT,
    base_commit_sha: str = "local",
    target_commit_sha: str = "local",
    calibration_path: Path | str | None = None,
    parent_diff_id: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Execute the full Track A static forensics pipeline for a ``(base, target)`` pair."""
    bdir = Path(base_dir).resolve()
    tdir = Path(target_dir).resolve()

    base_cfg = _load_config(bdir)
    target_cfg = _load_config(tdir)
    model_cfg = target_cfg or base_cfg

    t_idx = checkpoint_index(tdir)
    reg = default_profile_registry()
    profile = reg.resolve(model_cfg, sorted(t_idx.keys()))

    cal_obj: dict[str, Any] | None = None
    cal_sha: str | None = None
    cal_ref: dict[str, Any] | None = None
    if calibration_path is not None:
        cp = Path(calibration_path)
        cal_obj = json.loads(cp.read_text(encoding="utf-8"))
        cal_sha = sha256_file(cp)
        cal_ref = {"path": str(cp.resolve()), "sha256": cal_sha}

    session_path, session_manifest = create_session_manifest(
        session_id=session_id,
        base_dir=bdir,
        target_dir=tdir,
        profile_name=profile.name,
        base_commit_sha=base_commit_sha,
        target_commit_sha=target_commit_sha,
        forensics_root=forensics_root,
        parent_diff_id=parent_diff_id,
        calibration_ref=cal_ref,
    )
    session_dir = session_path.parent

    # Stream tensor diff first so non-tensor diff knows whether tensor dtypes match
    diff_out = stream_tensor_diff(bdir, tdir, profile, session_dir)
    tensor_rows = diff_out["tensor_rows"]
    dtypes_match = all(
        r.get("base_dtype") == r.get("target_dtype")
        for r in tensor_rows
        if r.get("base_dtype") is not None and r.get("target_dtype") is not None
    )

    nt_diff = diff_non_tensor_files(bdir, tdir, tensor_dtypes_match=dtypes_match)
    write_non_tensor_diff(session_dir, nt_diff)

    _, cert = write_integrity_cert(
        session_dir=session_dir,
        session_manifest=session_manifest,
        non_tensor_diff=nt_diff,
        calibration_artifact_sha256=cal_sha,
        warnings=diff_out["warnings"],
    )

    # Auto-raise Level 1 findings for security-relevant semantic non-tensor diffs
    findings = FindingsRegistry(session_dir)
    semantic_findings = []
    for idx, sem in enumerate(nt_diff.get("security_relevant_semantic", []), start=1):
        rec = findings.record(
            finding_id=f"l1_nontensor_{idx:03d}",
            level="1",
            kind="NON_TENSOR_SEMANTIC_DIFF",
            status="confirmed",
            evidence=sem,
        )
        semantic_findings.append(rec["finding_id"])

    cfg_text = (
        model_cfg["text_config"]
        if isinstance(model_cfg.get("text_config"), dict)
        else model_cfg
    )
    head_dim = cfg_text.get("head_dim")
    if head_dim is None and cfg_text.get("hidden_size") and cfg_text.get("num_attention_heads"):
        head_dim = int(cfg_text["hidden_size"]) // int(cfg_text["num_attention_heads"])

    stat_rows = run_weight_stats(
        bdir,
        tdir,
        profile,
        session_dir,
        model_config=model_cfg,
        calibration=cal_obj,
        head_dim=head_dim,
        device=device,
    )

    dense_summary = None
    if isinstance(profile, DenseProfile):
        dense_summary = _run_dense_neuron_and_cone_pass(
            base_dir=bdir,
            target_dir=tdir,
            session_dir=session_dir,
            profile=profile,
            model_config=model_cfg,
            tensor_rows=tensor_rows,
        )

    return {
        "session_id": session_id,
        "session_dir": str(session_dir),
        "profile_name": profile.name,
        "integrity_cert": cert,
        "tensors_total": len(tensor_rows),
        "tensors_modified": sum(1 for r in tensor_rows if r["status"] == "modified"),
        "weight_stat_rows": len(stat_rows),
        "semantic_non_tensor_findings": semantic_findings,
        "dense_summary": dense_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Track A static neural diff forensics on a pinned checkpoint pair."
    )
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--base", required=True, help="Path to base checkpoint directory")
    parser.add_argument("--target", required=True, help="Path to target checkpoint directory")
    parser.add_argument("--forensics-root", default=str(DEFAULT_FORENSICS_ROOT))
    parser.add_argument("--base-commit", default="local")
    parser.add_argument("--target-commit", default="local")
    parser.add_argument("--calibration", default=None, help="Optional frozen L1 calibration JSON")
    parser.add_argument("--parent-diff-id", default=None)
    parser.add_argument("--device", default=None, help="Optional device for randomized SVD (cpu/cuda)")
    args = parser.parse_args(argv)

    summary = run_static_forensics(
        session_id=args.session_id,
        base_dir=args.base,
        target_dir=args.target,
        forensics_root=args.forensics_root,
        base_commit_sha=args.base_commit,
        target_commit_sha=args.target_commit,
        calibration_path=args.calibration,
        parent_diff_id=args.parent_diff_id,
        device=args.device,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
