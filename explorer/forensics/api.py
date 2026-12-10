"""Read-only Parquet/JSON-direct FastAPI routes & subprocess job API (Spec 01 §4.3).

Design invariants:
- ZERO in-process GPU model loading (never imports ``Runtime`` or loads weights).
- Reads Track A/B Parquet and JSON artifacts directly inside ``.venv`` via ``pyarrow``
  (zero mandatory ``duckdb`` or ``zarr`` imports).
- Enforces strict identifier validation (``^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$``) and
  ``Path.resolve().is_relative_to(forensics_dir)`` on every single route.
- Subprocess job submission accepts ONLY strictly allowlisted ``job_type`` values and
  constructs argv server-side without ``shell=True``.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse

from .job_runner import DEFAULT_MAX_LOG_TAIL_BYTES, ForensicsJobRunner
from .manifest import sha256_file
from .registry import FindingsRegistry
from .schemas import UnsafeArtifactError, resolve_within, validate_identifier

MAX_REQUEST_BYTES = 128_000
MAX_ARTIFACT_ROWS = 2_000
DEFAULT_ARTIFACT_ROWS = 200
MAX_JSON_ARTIFACT_BYTES = 10 * 1024 * 1024

ALLOWED_REPORT_FILES: dict[str, str] = {
    "report.md": "text/markdown; charset=utf-8",
    "bundle.json": "application/json; charset=utf-8",
    "replay.py": "text/x-python; charset=utf-8",
    "replay_report.json": "application/json; charset=utf-8",
}

# Explicit allowlist mapping artifact kind -> candidate (relative_path, format) pairs.
ARTIFACT_CATALOG: dict[str, tuple[tuple[str, str], ...]] = {
    "session": (("session.json", "json"),),
    "integrity_cert": (("integrity_cert.json", "json"),),
    "non_tensor_diff": (("static/non_tensor_diff.json", "json"),),
    "tensor_diff": (("static/tensor_diff.parquet", "parquet"),),
    "weight_stats": (("static/weight_stats.parquet", "parquet"),),
    "spectral_summary": (("static/spectral_summary.parquet", "parquet"),),
    "dense_neuron_diff": (("static/dense_neuron_diff.parquet", "parquet"),),
    "dense_cone_diff": (("static/dense_cone_diff.parquet", "parquet"),),
    "moe_router_static": (("static/moe_router_static.parquet", "parquet"),),
    "moe_expert_diff": (("static/moe_expert_diff.parquet", "parquet"),),
    "recipe_audit": (("static/recipe_audit.json", "json"),),
    "preflight": (("dynamic/preflight.json", "json"),),
    "equivalence_check": (("dynamic/equivalence_check.json", "json"),),
    "corpus_divergence": (("dynamic/corpus_divergence.parquet", "parquet"),),
    "router_dynamic": (("dynamic/router_dynamic.parquet", "parquet"),),
    "specguard": (("dynamic/specguard.parquet", "parquet"),),
    "loop_telemetry": (
        ("dynamic/loop_telemetry.parquet", "parquet"),
        ("dynamic/loop_telemetry.json", "json"),
    ),
    "sae_features": (
        ("dynamic/sae_features.parquet", "parquet"),
        ("dynamic/sae_features.json", "json"),
    ),
    "probe_results": (
        ("dynamic/probe_results.json", "json"),
        ("dynamic/probe_results.parquet", "parquet"),
    ),
    "fuzz_candidates": (
        ("fuzz/candidates.parquet", "parquet"),
        ("fuzz/candidates.json", "json"),
    ),
    "fuzz_eval": (("fuzz/eval_2x2.json", "json"),),
    "causal_localization": (("causal/localization.json", "json"),),
    "lineage": (("lineage.json", "json"),),
}

# Allowlisted subprocess entrypoints (resolved strictly under <repo_root>/sweep/).
ALLOWED_JOB_SPECS: dict[str, dict[str, Any]] = {
    "static_diff": {"script": "forensics_static.py", "queue": "cpu"},
    "dense_forensics": {"script": "forensics_dense.py", "queue": "gpu"},
    "recipe_audit": {"script": "forensics_recipe.py", "queue": "cpu"},
    "lora_audit": {"script": "forensics_lora.py", "queue": "cpu"},
    "lineage_audit": {"script": "forensics_lineage.py", "queue": "cpu"},
}


def _sanitize_json_value(value: Any) -> Any:
    """Convert non-finite floats (NaN/Inf) and non-JSON scalars safely."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _read_parquet_page(
    path: Path,
    *,
    offset: int = 0,
    limit: int = DEFAULT_ARTIFACT_ROWS,
    sort_by: str | None = None,
    descending: bool = True,
    filter_col: str | None = None,
    filter_val: str | None = None,
) -> dict[str, Any]:
    """Read bounded rows from a Parquet file directly via ``pyarrow``."""
    pf = pq.ParquetFile(path)
    columns = list(pf.schema_arrow.names)
    total_rows = int(pf.metadata.num_rows) if pf.metadata is not None else 0
    safe_offset = max(0, int(offset))
    safe_limit = max(1, min(int(limit), MAX_ARTIFACT_ROWS))

    if sort_by is not None and sort_by not in columns:
        raise ValueError(f"Unknown sort_by column {sort_by!r}; available: {columns}")
    if filter_col is not None and filter_col not in columns:
        raise ValueError(f"Unknown filter_col {filter_col!r}; available: {columns}")

    # Fast streaming slice when neither sorting nor filtering is requested.
    if sort_by is None and filter_col is None:
        rows: list[dict[str, Any]] = []
        seen = 0
        end = safe_offset + safe_limit
        for batch in pf.iter_batches(batch_size=min(2048, max(safe_limit, 256))):
            batch_len = batch.num_rows
            if seen + batch_len <= safe_offset:
                seen += batch_len
                continue
            start_in_batch = max(0, safe_offset - seen)
            take = min(batch_len - start_in_batch, end - (seen + start_in_batch))
            if take > 0:
                sliced = batch.slice(start_in_batch, take)
                rows.extend(_sanitize_json_value(r) for r in sliced.to_pylist())
            seen += batch_len
            if seen >= end:
                break
        return {
            "format": "parquet",
            "columns": columns,
            "total_rows": total_rows,
            "matched_rows": total_rows,
            "offset": safe_offset,
            "limit": safe_limit,
            "rows": rows,
        }

    # Bounded in-memory sort/filter for Track A/B summary tables.
    table = pf.read()
    all_rows = [_sanitize_json_value(r) for r in table.to_pylist()]
    if filter_col is not None and filter_val is not None:
        needle = str(filter_val).lower()
        all_rows = [
            r for r in all_rows if needle in str(r.get(filter_col, "")).lower()
        ]
    matched_rows = len(all_rows)
    if sort_by is not None:
        def _sort_key(row: dict[str, Any]) -> tuple[int, Any]:
            val = row.get(sort_by)
            if val is None:
                return (1, "")
            if isinstance(val, (int, float)):
                return (0, float(val))
            return (0, str(val))

        non_null = [r for r in all_rows if r.get(sort_by) is not None]
        nulls = [r for r in all_rows if r.get(sort_by) is None]
        non_null.sort(key=_sort_key, reverse=descending)
        all_rows = non_null + nulls

    page = all_rows[safe_offset : safe_offset + safe_limit]
    return {
        "format": "parquet",
        "columns": columns,
        "total_rows": total_rows,
        "matched_rows": matched_rows,
        "offset": safe_offset,
        "limit": safe_limit,
        "rows": page,
    }


def _read_json_artifact(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    if size > MAX_JSON_ARTIFACT_BYTES:
        raise HTTPException(
            413,
            f"JSON artifact {path.name} exceeds {MAX_JSON_ARTIFACT_BYTES} bytes",
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "format": "json",
        "bytes": size,
        "data": _sanitize_json_value(data),
    }


def _resolve_session_dir(forensics_root: Path, session_id: str) -> Path:
    validate_identifier(session_id, "session_id")
    sessions_root = (forensics_root / "sessions").resolve()
    sdir = resolve_within(sessions_root, session_id)
    if not sdir.is_dir() or not (sdir / "session.json").is_file():
        raise KeyError(f"Forensics session not found: {session_id}")
    return sdir


def _available_artifacts(sdir: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for kind, candidates in ARTIFACT_CATALOG.items():
        for rel, fmt in candidates:
            target = resolve_within(sdir, rel)
            if target.is_file():
                found[kind] = fmt
                break
    return found


def _list_session_reports(sdir: Path, session_id: str) -> list[dict[str, Any]]:
    reports_root = sdir / "reports"
    if not reports_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for rep_dir in sorted(reports_root.iterdir()):
        if not rep_dir.is_dir():
            continue
        try:
            validate_identifier(rep_dir.name, "report_id")
            resolved_rep = resolve_within(reports_root, rep_dir.name)
        except (ValueError, UnsafeArtifactError):
            continue
        files: list[dict[str, Any]] = []
        for fname in sorted(ALLOWED_REPORT_FILES):
            fpath = resolve_within(resolved_rep, fname)
            if fpath.is_file():
                files.append(
                    {
                        "filename": fname,
                        "bytes": fpath.stat().st_size,
                        "sha256": sha256_file(fpath),
                        "download_url": (
                            f"/api/forensics/sessions/{session_id}/reports/{rep_dir.name}/{fname}"
                        ),
                    }
                )
        if files:
            out.append({"report_id": rep_dir.name, "files": files})
    return out


def _finding_status_counts(findings: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"confirmed": 0, "refuted_negative": 0, "inconclusive": 0, "open": 0}
    for item in findings:
        st = str(item.get("status", "open"))
        if st in counts:
            counts[st] += 1
    return counts


def _build_allowlisted_job_command(
    payload: dict[str, Any],
    *,
    repo_root: Path,
    forensics_root: Path,
) -> tuple[list[str], str, str | None, dict[str, Any]]:
    """Construct a safe argv strictly from an allowlisted ``job_type``."""
    job_type = payload.get("job_type")
    if not isinstance(job_type, str) or job_type not in ALLOWED_JOB_SPECS:
        raise ValueError(
            f"Unsupported job_type {job_type!r}; allowed: {sorted(ALLOWED_JOB_SPECS)}"
        )
    spec = ALLOWED_JOB_SPECS[job_type]
    script_path = resolve_within(repo_root / "sweep", spec["script"])
    if not script_path.is_file():
        raise FileNotFoundError(f"Forensics script not available: {spec['script']}")

    queue = str(payload.get("queue") or spec["queue"])
    if queue not in ("cpu", "gpu"):
        raise ValueError(f"Unsupported queue {queue!r}")

    session_id = payload.get("session_id")
    if session_id is not None:
        validate_identifier(session_id, "session_id")

    argv = [sys.executable, str(script_path)]
    if session_id is not None:
        argv.extend(["--session-id", session_id])
    argv.extend(["--forensics-root", str(forensics_root)])

    # Optional structured parameters (strictly validated; never shell-interpolated).
    for flag, key in (
        ("--profile", "profile_name"),
        ("--base-commit", "base_commit_sha"),
        ("--target-commit", "target_commit_sha"),
    ):
        val = payload.get(key)
        if val is not None:
            validate_identifier(str(val), key)
            argv.extend([flag, str(val)])

    # Checkpoint/adapter paths must resolve under repo_root or forensics_root.
    for flag, key in (
        ("--base", "base_dir"),
        ("--target", "target_dir"),
        ("--adapter", "adapter_dir"),
        ("--calibration", "calibration_path"),
    ):
        raw_path = payload.get(key)
        if raw_path is None:
            continue
        p = Path(str(raw_path)).resolve()
        if not (p.is_relative_to(repo_root) or p.is_relative_to(forensics_root)):
            raise UnsafeArtifactError(
                f"Path for {key} must stay within workspace or forensics root: {raw_path!r}"
            )
        argv.extend([flag, str(p)])

    meta = {
        "job_type": job_type,
        "script": spec["script"],
        "requested_params": {
            k: v
            for k, v in payload.items()
            if k in ("session_id", "profile_name", "queue", "base_commit_sha", "target_commit_sha")
        },
    }
    return argv, queue, session_id, meta


def install_forensics_routes(
    app: FastAPI,
    forensics_dir: Path | str,
    *,
    runner: ForensicsJobRunner | None = None,
    repo_root: Path | str | None = None,
) -> ForensicsJobRunner:
    """Mount read-only Parquet/JSON-direct & job-runner routes onto ``app``.

    Does NOT load any model or touch GPU memory in-process.
    """
    root = Path(forensics_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "sessions").mkdir(parents=True, exist_ok=True)
    resolved_repo = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    job_runner = runner if runner is not None else ForensicsJobRunner(root)
    app.state.forensics_runner = job_runner
    app.state.forensics_root = root

    async def _read_json_body(request: Request) -> dict[str, Any]:
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_REQUEST_BYTES:
                raise HTTPException(413, "Forensics request payload too large")
            raw.extend(chunk)
        try:
            obj = json.loads(raw) if raw else {}
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(400, "Expected a JSON object") from None
        if not isinstance(obj, dict):
            raise HTTPException(400, "Expected a JSON object")
        return obj

    def _raise_http(exc: Exception) -> None:
        if isinstance(exc, HTTPException):
            raise exc
        if isinstance(exc, KeyError):
            raise HTTPException(404, str(exc)) from exc
        if isinstance(exc, FileNotFoundError):
            raise HTTPException(404, str(exc)) from exc
        if isinstance(exc, OverflowError):
            raise HTTPException(429, str(exc)) from exc
        if isinstance(exc, UnsafeArtifactError):
            raise HTTPException(400, str(exc)) from exc
        if isinstance(exc, (ValueError, TypeError)):
            raise HTTPException(400, str(exc)) from exc
        raise HTTPException(500, str(exc)) from exc

    @app.get("/api/forensics/health")
    def forensics_health() -> dict[str, Any]:
        sessions_dir = root / "sessions"
        session_count = (
            sum(1 for p in sessions_dir.iterdir() if p.is_dir() and (p / "session.json").is_file())
            if sessions_dir.is_dir()
            else 0
        )
        jobs = job_runner.list_jobs(limit=200)
        active = sum(1 for j in jobs if j.get("status") in ("queued", "running"))
        return {
            "ok": True,
            "in_process_gpu_loaded": False,
            "storage_engine": "pyarrow-parquet-direct",
            "session_count": session_count,
            "active_jobs": active,
            "total_jobs": len(jobs),
            "allowed_job_types": sorted(ALLOWED_JOB_SPECS),
        }

    @app.get("/api/forensics/sessions")
    def list_sessions() -> dict[str, Any]:
        sessions_dir = root / "sessions"
        sessions: list[dict[str, Any]] = []
        if sessions_dir.is_dir():
            for sdir in sorted(sessions_dir.iterdir()):
                if not sdir.is_dir():
                    continue
                try:
                    validate_identifier(sdir.name, "session_id")
                    resolved = resolve_within(sessions_dir, sdir.name)
                except (ValueError, UnsafeArtifactError):
                    continue
                manifest_path = resolved / "session.json"
                if not manifest_path.is_file():
                    continue
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                cert_path = resolved / "integrity_cert.json"
                cert = (
                    json.loads(cert_path.read_text(encoding="utf-8"))
                    if cert_path.is_file()
                    else None
                )
                findings = FindingsRegistry(resolved).list_findings()
                sessions.append(
                    {
                        "session_id": manifest.get("session_id", sdir.name),
                        "profile_name": manifest.get("profile_name", "unknown"),
                        "created_at_utc": manifest.get("created_at_utc"),
                        "parent_diff_id": manifest.get("parent_diff_id"),
                        "base_commit_sha": (manifest.get("base") or {}).get("commit_sha"),
                        "target_commit_sha": (manifest.get("target") or {}).get("commit_sha"),
                        "has_integrity_cert": cert is not None,
                        "tokenizer_and_template_identical": (
                            cert.get("tokenizer_and_template_identical") if cert else None
                        ),
                        "finding_counts": _finding_status_counts(findings),
                        "total_findings": len(findings),
                        "artifacts_available": _available_artifacts(resolved),
                        "reports": _list_session_reports(resolved, sdir.name),
                    }
                )
        sessions.sort(key=lambda s: str(s.get("created_at_utc") or ""), reverse=True)
        return {"sessions": sessions}

    @app.get("/api/forensics/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        try:
            sdir = _resolve_session_dir(root, session_id)
            manifest = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
            cert_path = sdir / "integrity_cert.json"
            cert = (
                json.loads(cert_path.read_text(encoding="utf-8"))
                if cert_path.is_file()
                else None
            )
            nt_path = sdir / "static" / "non_tensor_diff.json"
            non_tensor_diff = (
                json.loads(nt_path.read_text(encoding="utf-8"))
                if nt_path.is_file()
                else None
            )
            pf_path = sdir / "dynamic" / "preflight.json"
            preflight = (
                json.loads(pf_path.read_text(encoding="utf-8"))
                if pf_path.is_file()
                else None
            )
            findings = FindingsRegistry(sdir).list_findings()
            return _sanitize_json_value(
                {
                    "session": manifest,
                    "integrity_cert": cert,
                    "non_tensor_diff": non_tensor_diff,
                    "preflight": preflight,
                    "findings": findings,
                    "finding_counts": _finding_status_counts(findings),
                    "artifacts_available": _available_artifacts(sdir),
                    "reports": _list_session_reports(sdir, session_id),
                }
            )
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/forensics/sessions/{session_id}/findings")
    def get_session_findings(
        session_id: str,
        level: str | None = None,
        status: str | None = None,
        kind: str | None = None,
    ) -> dict[str, Any]:
        try:
            sdir = _resolve_session_dir(root, session_id)
            findings = FindingsRegistry(sdir).list_findings()
            if level is not None:
                findings = [f for f in findings if str(f.get("level")) == level]
            if status is not None:
                findings = [f for f in findings if str(f.get("status")) == status]
            if kind is not None:
                findings = [f for f in findings if str(f.get("kind")) == kind]
            return {
                "session_id": session_id,
                "counts": _finding_status_counts(findings),
                "findings": _sanitize_json_value(findings),
            }
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/forensics/sessions/{session_id}/artifact/{kind}")
    async def get_session_artifact(
        session_id: str,
        kind: str,
        offset: int = 0,
        limit: int = DEFAULT_ARTIFACT_ROWS,
        sort_by: str | None = None,
        descending: bool = True,
        filter_col: str | None = None,
        filter_val: str | None = None,
    ) -> dict[str, Any]:
        try:
            validate_identifier(kind, "artifact_kind")
            if kind not in ARTIFACT_CATALOG:
                raise ValueError(
                    f"Unknown artifact kind {kind!r}; allowed: {sorted(ARTIFACT_CATALOG)}"
                )
            sdir = _resolve_session_dir(root, session_id)
            chosen_path: Path | None = None
            chosen_fmt: str | None = None
            for rel, fmt in ARTIFACT_CATALOG[kind]:
                candidate = resolve_within(sdir, rel)
                if candidate.is_file():
                    chosen_path = candidate
                    chosen_fmt = fmt
                    break
            if chosen_path is None or chosen_fmt is None:
                raise FileNotFoundError(
                    f"Artifact {kind!r} is not present in session {session_id!r}"
                )
            if chosen_fmt == "parquet":
                payload = await asyncio.to_thread(
                    _read_parquet_page,
                    chosen_path,
                    offset=offset,
                    limit=limit,
                    sort_by=sort_by,
                    descending=descending,
                    filter_col=filter_col,
                    filter_val=filter_val,
                )
            else:
                payload = await asyncio.to_thread(_read_json_artifact, chosen_path)
            return {"session_id": session_id, "kind": kind, **payload}
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/forensics/sessions/{session_id}/reports")
    def list_reports(session_id: str) -> dict[str, Any]:
        try:
            sdir = _resolve_session_dir(root, session_id)
            return {
                "session_id": session_id,
                "reports": _list_session_reports(sdir, session_id),
            }
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/forensics/sessions/{session_id}/reports/{report_id}/{filename}")
    def download_report_file(
        session_id: str,
        report_id: str,
        filename: str,
    ) -> FileResponse:
        try:
            sdir = _resolve_session_dir(root, session_id)
            validate_identifier(report_id, "report_id")
            if filename not in ALLOWED_REPORT_FILES:
                raise ValueError(
                    f"Report file {filename!r} is not allowed; expected one of {sorted(ALLOWED_REPORT_FILES)}"
                )
            reports_root = resolve_within(sdir, "reports")
            rep_dir = resolve_within(reports_root, report_id)
            target = resolve_within(rep_dir, filename)
            if not target.is_file():
                raise FileNotFoundError(
                    f"Report file {filename!r} not found in {session_id}/{report_id}"
                )
            return FileResponse(
                path=target,
                media_type=ALLOWED_REPORT_FILES[filename],
                filename=f"{session_id}_{report_id}_{filename}",
            )
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/forensics/jobs")
    def list_jobs(
        session_id: str | None = None,
        queue: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        try:
            jobs = job_runner.list_jobs(session_id=session_id, queue=queue, limit=limit)
            return {"jobs": _sanitize_json_value(jobs)}
        except Exception as exc:
            _raise_http(exc)

    @app.post("/api/forensics/jobs")
    async def submit_job(request: Request) -> dict[str, Any]:
        try:
            payload = await _read_json_body(request)
            argv, queue, session_id, meta = _build_allowlisted_job_command(
                payload,
                repo_root=resolved_repo,
                forensics_root=root,
            )
            record = await asyncio.to_thread(
                job_runner.submit,
                command=argv,
                queue=queue,
                job_type=meta["job_type"],
                session_id=session_id,
                cwd=resolved_repo,
                metadata=meta,
            )
            return {"job": _sanitize_json_value(record)}
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/forensics/jobs/{job_id}")
    def get_job(
        job_id: str,
        include_log_tail: bool = False,
        max_log_bytes: int = DEFAULT_MAX_LOG_TAIL_BYTES,
    ) -> dict[str, Any]:
        try:
            record = job_runner.get(
                job_id,
                include_log_tail=include_log_tail,
                max_log_bytes=max_log_bytes,
            )
            return {"job": _sanitize_json_value(record)}
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/forensics/jobs/{job_id}/log")
    def get_job_log(
        job_id: str,
        max_log_bytes: int = DEFAULT_MAX_LOG_TAIL_BYTES,
    ) -> PlainTextResponse:
        try:
            job_runner.get(job_id)  # Validate ID and confirm existence
            tail = job_runner.read_log_tail(job_id, max_bytes=max_log_bytes)
            return PlainTextResponse(tail)
        except Exception as exc:
            _raise_http(exc)

    @app.post("/api/forensics/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(job_runner.cancel, job_id)
        except Exception as exc:
            _raise_http(exc)

    return job_runner
