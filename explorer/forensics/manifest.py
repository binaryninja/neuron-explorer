"""Session manifests, plain SHA-256 digests, Track A storage, and preflight (Spec 01).

Uses plain ``hashlib.sha256`` and ``json.dumps(..., sort_keys=True)`` only (no PKI/signing).
Track A artifacts use ``.venv``-native Parquet (``pyarrow``) + ``.safetensors`` / ``.npz``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from .schemas import validate_identifier, validate_payload

SCHEMA_VERSION = "1.0"
DEFAULT_FORENSICS_ROOT = Path("explorer/cache/forensics")
MIN_MEM_AVAILABLE_GIB = 12.0


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """Compute plain streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_json(data: Any) -> str:
    """Compute plain SHA-256 hex digest of standard sorted JSON."""
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path | str, data: Any) -> Path:
    """Write JSON atomically via a ``.tmp`` sibling file."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def hash_directory_files(
    root: Path | str,
    *,
    exclude_dirs: tuple[str, ...] = (".git", "__pycache__"),
) -> dict[str, str]:
    """Hash every regular file under ``root`` relative to ``root`` using POSIX paths."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {base}")
    hashes: dict[str, str] = {}
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(base)
        if any(part in exclude_dirs for part in rel.parts):
            continue
        hashes[rel.as_posix()] = sha256_file(p)
    return hashes


def session_dir_for(
    session_id: str,
    forensics_root: Path | str = DEFAULT_FORENSICS_ROOT,
) -> Path:
    validate_identifier(session_id, "session_id")
    return Path(forensics_root) / "sessions" / session_id


def create_session_manifest(
    *,
    session_id: str,
    base_dir: Path | str,
    target_dir: Path | str,
    profile_name: str,
    base_commit_sha: str = "local",
    target_commit_sha: str = "local",
    forensics_root: Path | str = DEFAULT_FORENSICS_ROOT,
    parent_diff_id: str | None = None,
    calibration_ref: dict[str, Any] | None = None,
    base_file_sha256s: dict[str, str] | None = None,
    target_file_sha256s: dict[str, str] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Create and persist ``session.json`` for a pinned ``(base, target)`` pair."""
    validate_identifier(session_id, "session_id")
    if parent_diff_id is not None:
        validate_identifier(parent_diff_id, "parent_diff_id")

    sdir = session_dir_for(session_id, forensics_root)
    for sub in ("static", "dynamic", "fuzz", "causal", "findings", "reports"):
        (sdir / sub).mkdir(parents=True, exist_ok=True)

    base_hashes = (
        dict(base_file_sha256s)
        if base_file_sha256s is not None
        else hash_directory_files(base_dir)
    )
    target_hashes = (
        dict(target_file_sha256s)
        if target_file_sha256s is not None
        else hash_directory_files(target_dir)
    )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "created_at_utc": utc_now_iso(),
        "profile_name": profile_name,
        "parent_diff_id": parent_diff_id,
        "calibration_ref": calibration_ref,
        "base": {
            "path": str(Path(base_dir).resolve()),
            "commit_sha": base_commit_sha,
            "file_sha256s": base_hashes,
        },
        "target": {
            "path": str(Path(target_dir).resolve()),
            "commit_sha": target_commit_sha,
            "file_sha256s": target_hashes,
        },
    }
    validate_payload("session", manifest)
    out_path = atomic_write_json(sdir / "session.json", manifest)
    return out_path, manifest


def write_integrity_cert(
    *,
    session_dir: Path | str,
    session_manifest: dict[str, Any],
    non_tensor_diff: dict[str, Any],
    calibration_artifact_sha256: str | None = None,
    recipe_provenance: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Persist Level 0 ``integrity_cert.json`` (plain SHA-256 metadata record)."""
    cert: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "level": 0,
        "session_id": session_manifest["session_id"],
        "created_at_utc": utc_now_iso(),
        "base_commit_sha": session_manifest["base"]["commit_sha"],
        "target_commit_sha": session_manifest["target"]["commit_sha"],
        "base_manifest_sha256": sha256_json(session_manifest["base"]["file_sha256s"]),
        "target_manifest_sha256": sha256_json(
            session_manifest["target"]["file_sha256s"]
        ),
        "tokenizer_and_template_identical": bool(
            non_tensor_diff["tokenizer_and_template_identical"]
        ),
        "non_tensor_semantic_count": len(
            non_tensor_diff.get("security_relevant_semantic", [])
        ),
        "non_tensor_cosmetic_count": len(non_tensor_diff.get("cosmetic_metadata", [])),
        "calibration_artifact_sha256": calibration_artifact_sha256,
        "recipe_provenance": recipe_provenance,
        "warnings": list(warnings or []),
    }
    validate_payload("integrity_cert", cert)
    out_path = atomic_write_json(Path(session_dir) / "integrity_cert.json", cert)
    return out_path, cert


# ---- Track A .venv-native storage helpers (Parquet + safetensors / NPZ) ----


def write_parquet_rows(
    path: Path | str,
    rows: list[dict[str, Any]],
    schema: pa.Schema | None = None,
) -> Path:
    """Write a list of row dicts to Parquet via ``pyarrow`` (atomic via ``.tmp``)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        table = pa.Table.from_pylist(rows, schema=schema)
    elif schema is not None:
        table = pa.Table.from_pylist([], schema=schema)
    else:
        table = pa.table({})
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, dest)
    return dest


def read_parquet_rows(path: Path | str) -> list[dict[str, Any]]:
    """Read Parquet table rows into Python dicts via ``pyarrow``."""
    return pq.read_table(Path(path)).to_pylist()


def write_bounded_safetensors(
    path: Path | str,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Persist bounded tensor shards (e.g., top-32 SVD vectors) as ``.safetensors``."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    contiguous = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    save_safetensors(contiguous, str(tmp), metadata=metadata or {})
    os.replace(tmp, dest)
    return dest


def read_bounded_safetensors(path: Path | str) -> dict[str, torch.Tensor]:
    return load_safetensors(str(Path(path)), device="cpu")


def write_bounded_npz(path: Path | str, arrays: dict[str, np.ndarray]) -> Path:
    """Persist bounded numpy arrays (e.g., ``cross_layer_sim.npz``) without pickle."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
    os.replace(tmp, dest)
    return dest


def read_bounded_npz(path: Path | str) -> dict[str, np.ndarray]:
    """Read an ``.npz`` shard with ``allow_pickle=False`` strictly enforced."""
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


# ---- Host RAM & GPU preflight ----


def read_mem_available_gib() -> float | None:
    """Read Linux ``MemAvailable`` in GiB from ``/proc/meminfo``."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return round(int(parts[1]) / (1024.0 * 1024.0), 3)
    return None


def collect_resource_preflight(
    *,
    min_mem_available_gib: float = MIN_MEM_AVAILABLE_GIB,
    min_free_vram_gib: float | None = None,
) -> dict[str, Any]:
    """Collect host RAM and optional GPU VRAM headroom metrics for ``dynamic/preflight.json``."""
    mem_avail = read_mem_available_gib()
    gpu_info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    free_vram_gib: float | None = None
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        free_vram_gib = round(free_b / (1024.0**3), 3)
        gpu_info.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "free_vram_gib": free_vram_gib,
                "total_vram_gib": round(total_b / (1024.0**3), 3),
            }
        )

    mem_ok = mem_avail is None or mem_avail >= min_mem_available_gib
    vram_ok = (
        True
        if min_free_vram_gib is None
        else (free_vram_gib is not None and free_vram_gib >= min_free_vram_gib)
    )
    return {
        "checked_at_utc": utc_now_iso(),
        "mem_available_gib": mem_avail,
        "min_mem_available_gib": min_mem_available_gib,
        "mem_ok": mem_ok,
        "gpu": gpu_info,
        "min_free_vram_gib": min_free_vram_gib,
        "vram_ok": vram_ok,
        "ok": bool(mem_ok and vram_ok),
    }
