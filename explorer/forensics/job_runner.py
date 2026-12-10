"""Generalized ForensicsJobRunner with isolated GPU/CPU subprocess queues (Spec 01 §4.3).

Design invariants:
- Separate GPU queue (strict concurrency=1 + filesystem ``.gpu.lock`` + RAM/VRAM preflight)
  and CPU queue (bounded subprocess concurrency).
- Atomic ``.tmp`` JSON job persistence validated against ``SCHEMAS["job"]``.
- Linux ``/proc/<pid>/stat`` start-tick liveness checks and restart recovery
  (never relabeling jobs whose owning process is still alive).
- Cooperative-to-forced cancellation (``SIGTERM`` -> configurable grace -> ``SIGKILL``)
  against the child process group (``start_new_session=True``).
- Plain ``hashlib.sha256`` provenance digests only (no PKI/signing).
- Never uses ``shell=True``; API/MCP entrypoints map strictly allowlisted job types.
"""

from __future__ import annotations

import fcntl
import importlib.metadata
import json
import logging
import os
import platform
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

from .manifest import (
    DEFAULT_FORENSICS_ROOT,
    MIN_MEM_AVAILABLE_GIB,
    SCHEMA_VERSION,
    atomic_write_json,
    collect_resource_preflight,
    sha256_file,
    utc_now_iso,
)
from .schemas import resolve_within, validate_identifier, validate_payload

log = logging.getLogger(__name__)

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
VALID_QUEUES = frozenset({"cpu", "gpu"})
DEFAULT_MAX_LOG_TAIL_BYTES = 65_536
DEFAULT_KILL_GRACE_SECONDS = 5.0
DEFAULT_MAX_QUEUE_DEPTH = 16


def _process_start_ticks(pid: int) -> str | None:
    """Read Linux ``/proc/<pid>/stat`` starttime ticks to guard against PID reuse."""
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        # Field 2 is comm in parentheses (may contain spaces/parens); rsplit finds the last ')'.
        fields_after_comm = stat_text.rsplit(")", 1)[1].split()
        # Field 22 (starttime) is index 19 after the closing paren (field 3 is index 0).
        return fields_after_comm[19]
    except (OSError, IndexError, ValueError):
        return None


def _owner_alive(owner: Any) -> bool:
    """Return True if the recorded process owner is still running."""
    if not isinstance(owner, dict):
        return False
    pid = owner.get("pid")
    if type(pid) is not int or pid <= 0:
        return False
    recorded_start = owner.get("start")
    if recorded_start is not None:
        current_start = _process_start_ticks(pid)
        if current_start is not None:
            return current_start == recorded_start
        # If /proc/<pid>/stat disappeared, confirm via signal 0 before declaring dead.
        try:
            os.kill(pid, 0)
            return False  # /proc unreadable or PID vanished mid-race
        except PermissionError:
            return True
        except ProcessLookupError:
            return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False


def _current_owner() -> dict[str, Any]:
    pid = os.getpid()
    return {"pid": pid, "start": _process_start_ticks(pid)}


def collect_provenance(
    provenance_files: Sequence[Path | str] | None = None,
) -> dict[str, Any]:
    """Collect plain SHA-256 digests and runtime versions (no signing/PKI)."""
    prov: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {},
        "files_sha256": {},
    }
    for pkg in ("torch", "transformers", "pyarrow", "safetensors", "fastapi"):
        try:
            prov["packages"][pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    default_files = (
        [
            Path(__file__).with_name("manifest.py"),
            Path(__file__).with_name("schemas.py"),
            Path(__file__).with_name("registry.py"),
            Path(__file__).with_name("job_runner.py"),
        ]
        if provenance_files is None
        else [Path(p) for p in provenance_files]
    )
    for path in default_files:
        try:
            if path.is_file():
                prov["files_sha256"][path.name] = sha256_file(path)
        except OSError:
            continue
    return prov


class _FileLock:
    """Advisory exclusive file lock (``.gpu.lock``) via ``fcntl.flock``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh: Any = None

    def __enter__(self) -> "_FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a+", encoding="utf-8")
        fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


class ForensicsJobRunner:
    """Durable, process-isolated subprocess runner for Track A/B forensics jobs."""

    def __init__(
        self,
        forensics_root: Path | str = DEFAULT_FORENSICS_ROOT,
        *,
        max_cpu_workers: int = 2,
        max_queue_depth: int = DEFAULT_MAX_QUEUE_DEPTH,
        kill_grace_seconds: float = DEFAULT_KILL_GRACE_SECONDS,
        provenance_files: Sequence[Path | str] | None = None,
        preflight_fn: Callable[..., dict[str, Any]] = collect_resource_preflight,
        min_mem_available_gib: float = MIN_MEM_AVAILABLE_GIB,
        min_free_vram_gib: float | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        self.forensics_root = Path(forensics_root).resolve()
        self.jobs_dir = self.forensics_root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.gpu_lock_path = self.jobs_dir / ".gpu.lock"

        self.max_cpu_workers = max(1, int(max_cpu_workers))
        self.max_queue_depth = max(1, int(max_queue_depth))
        self.kill_grace_seconds = max(0.05, float(kill_grace_seconds))
        self.preflight_fn = preflight_fn
        self.min_mem_available_gib = float(min_mem_available_gib)
        self.min_free_vram_gib = min_free_vram_gib
        self.env_overrides = dict(env_overrides or {})

        self._lock = threading.RLock()
        self._closed = False
        self._owner = _current_owner()
        self.provenance = collect_provenance(provenance_files)

        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_procs: dict[str, subprocess.Popen[bytes]] = {}
        self._active_pids: dict[str, int] = {}

        # Separate GPU (strict concurrency=1) and CPU subprocess pools.
        self._gpu_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="forensics-gpu-job"
        )
        self._cpu_pool = ThreadPoolExecutor(
            max_workers=self.max_cpu_workers, thread_name_prefix="forensics-cpu-job"
        )

        self.recover_stale_jobs()

    def _job_json_path(self, job_id: str) -> Path:
        validate_identifier(job_id, "job_id")
        return resolve_within(self.jobs_dir, f"{job_id}.json")

    def _job_log_path(self, job_id: str) -> Path:
        validate_identifier(job_id, "job_id")
        return resolve_within(self.jobs_dir, f"{job_id}.log")

    def _persist(self, record: dict[str, Any]) -> None:
        validate_payload("job", record)
        atomic_write_json(self._job_json_path(record["job_id"]), record)

    def recover_stale_jobs(self) -> list[str]:
        """Recover orphaned non-terminal jobs whose owning processes are no longer alive."""
        recovered: list[str] = []
        with self._lock:
            for path in sorted(self.jobs_dir.glob("*.json")):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    log.warning("Skipping unreadable forensics job file %s", path.name)
                    continue
                if not isinstance(record, dict) or "job_id" not in record:
                    continue
                if record.get("status") in TERMINAL_STATUSES:
                    continue
                sub_alive = _owner_alive(record.get("subprocess_owner"))
                runner_alive = _owner_alive(record.get("owner"))
                if sub_alive or runner_alive:
                    continue
                record["status"] = "failed"
                record["interrupted"] = True
                record["error"] = (
                    "Runner process stopped before job finished (recovered on restart)."
                )
                record["finished_at_utc"] = utc_now_iso()
                try:
                    self._persist(record)
                    recovered.append(record["job_id"])
                except Exception as exc:
                    log.warning(
                        "Failed persisting recovered job %s: %s",
                        record.get("job_id"),
                        exc,
                    )
        return recovered

    def submit(
        self,
        *,
        command: Sequence[str],
        queue: str = "cpu",
        job_type: str = "custom",
        session_id: str | None = None,
        job_id: str | None = None,
        cwd: Path | str | None = None,
        metadata: dict[str, Any] | None = None,
        require_preflight: bool | None = None,
        min_free_vram_gib: float | None = None,
    ) -> dict[str, Any]:
        """Enqueue a subprocess job onto the isolated ``cpu`` or ``gpu`` queue."""
        if queue not in VALID_QUEUES:
            raise ValueError(f"Unsupported queue {queue!r}; expected 'cpu' or 'gpu'")
        argv = [str(part) for part in command]
        if not argv or not argv[0].strip():
            raise ValueError("command must be a non-empty argument list")
        if session_id is not None:
            validate_identifier(session_id, "session_id")
        jid = job_id if job_id is not None else f"job-{uuid.uuid4().hex[:16]}"
        validate_identifier(jid, "job_id")

        run_cwd = str(Path(cwd).resolve()) if cwd is not None else str(Path.cwd().resolve())
        do_preflight = (queue == "gpu") if require_preflight is None else bool(require_preflight)
        vram_floor = self.min_free_vram_gib if min_free_vram_gib is None else min_free_vram_gib

        with self._lock:
            if self._closed:
                raise RuntimeError("ForensicsJobRunner is shutting down")
            if self._job_json_path(jid).exists() or jid in self._jobs:
                raise ValueError(f"Job ID already exists: {jid!r}")
            if len(self._cancel_events) >= self.max_queue_depth:
                raise OverflowError(
                    f"Job queue full ({self.max_queue_depth} active jobs). Wait or cancel a job."
                )

            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "job_id": jid,
                "job_type": str(job_type),
                "session_id": session_id,
                "queue": queue,
                "status": "queued",
                "created_at_utc": utc_now_iso(),
                "started_at_utc": None,
                "finished_at_utc": None,
                "command": argv,
                "cwd": run_cwd,
                "log_path": str(self._job_log_path(jid)),
                "exit_code": None,
                "interrupted": False,
                "error": None,
                "preflight": None,
                "metadata": dict(metadata or {}),
                "provenance": self.provenance,
                "owner": self._owner,
                "subprocess_owner": None,
            }
            self._persist(record)
            self._jobs[jid] = record
            self._cancel_events[jid] = threading.Event()

            pool = self._gpu_pool if queue == "gpu" else self._cpu_pool
            pool.submit(self._execute_job, jid, do_preflight, vram_floor)
            return self._public_view(record)

    def _public_view(self, record: dict[str, Any]) -> dict[str, Any]:
        return dict(record)

    def _terminate_process_group(self, proc: subprocess.Popen[bytes]) -> None:
        """Send SIGTERM to process group, wait grace period, then escalate to SIGKILL."""
        if proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None

        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except OSError:
            pass

        deadline = time.monotonic() + self.kill_grace_seconds
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.05)

        if proc.poll() is None:
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def _execute_job(
        self,
        job_id: str,
        do_preflight: bool,
        vram_floor: float | None,
    ) -> None:
        with self._lock:
            cancel_event = self._cancel_events.get(job_id)
            record = self._jobs.get(job_id)
            if cancel_event is None or record is None:
                return
            if cancel_event.is_set() or record["status"] == "cancelled":
                record["status"] = "cancelled"
                record["finished_at_utc"] = utc_now_iso()
                self._persist(record)
                self._cancel_events.pop(job_id, None)
                return
            queue = record["queue"]

        if queue == "gpu":
            with _FileLock(self.gpu_lock_path):
                self._run_subprocess(job_id, cancel_event, do_preflight, vram_floor)
        else:
            self._run_subprocess(job_id, cancel_event, do_preflight, vram_floor)

    def _run_subprocess(
        self,
        job_id: str,
        cancel_event: threading.Event,
        do_preflight: bool,
        vram_floor: float | None,
    ) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            if cancel_event.is_set():
                record["status"] = "cancelled"
                record["finished_at_utc"] = utc_now_iso()
                self._persist(record)
                self._cancel_events.pop(job_id, None)
                return
            record["status"] = "running"
            record["started_at_utc"] = utc_now_iso()
            self._persist(record)
            argv = list(record["command"])
            run_cwd = record["cwd"]
            log_path = self._job_log_path(job_id)

        if do_preflight:
            try:
                preflight = self.preflight_fn(
                    min_mem_available_gib=self.min_mem_available_gib,
                    min_free_vram_gib=vram_floor,
                )
            except Exception as exc:
                preflight = {"ok": False, "error": str(exc)}
            with self._lock:
                record["preflight"] = preflight
                if not preflight.get("ok", False):
                    record["status"] = "failed"
                    record["error"] = (
                        f"Resource preflight failed: mem_ok={preflight.get('mem_ok')}, "
                        f"vram_ok={preflight.get('vram_ok')}"
                    )
                    record["finished_at_utc"] = utc_now_iso()
                    self._persist(record)
                    self._cancel_events.pop(job_id, None)
                    return
                self._persist(record)

        proc: subprocess.Popen[bytes] | None = None
        env = dict(os.environ)
        env.update(self.env_overrides)
        env.setdefault("PYTHONUNBUFFERED", "1")
        env["FORENSICS_JOB_ID"] = job_id

        try:
            with log_path.open("wb") as log_fh:
                proc = subprocess.Popen(
                    argv,
                    cwd=run_cwd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                with self._lock:
                    self._active_procs[job_id] = proc
                    self._active_pids[job_id] = proc.pid
                    record["subprocess_owner"] = {
                        "pid": proc.pid,
                        "start": _process_start_ticks(proc.pid),
                    }
                    self._persist(record)

                while True:
                    rc = proc.poll()
                    if rc is not None:
                        break
                    if cancel_event.is_set():
                        self._terminate_process_group(proc)
                        rc = proc.poll()
                        break
                    time.sleep(0.05)

            with self._lock:
                record["exit_code"] = rc
                if cancel_event.is_set():
                    record["status"] = "cancelled"
                elif rc == 0:
                    record["status"] = "succeeded"
                else:
                    record["status"] = "failed"
                    record["error"] = f"Subprocess exited with code {rc}"
                record["finished_at_utc"] = utc_now_iso()
                self._persist(record)
        except Exception as exc:
            log.exception("Forensics job %s failed to execute", job_id)
            with self._lock:
                record["status"] = "cancelled" if cancel_event.is_set() else "failed"
                record["error"] = str(exc)
                record["finished_at_utc"] = utc_now_iso()
                self._persist(record)
        finally:
            with self._lock:
                self._active_procs.pop(job_id, None)
                self._active_pids.pop(job_id, None)
                self._cancel_events.pop(job_id, None)

    def get(self, job_id: str, *, include_log_tail: bool = False, max_log_bytes: int = DEFAULT_MAX_LOG_TAIL_BYTES) -> dict[str, Any]:
        """Return durable job state (and optional bounded log tail)."""
        path = self._job_json_path(job_id)
        with self._lock:
            if job_id in self._jobs:
                record = self._public_view(self._jobs[job_id])
            elif path.is_file():
                record = json.loads(path.read_text(encoding="utf-8"))
            else:
                raise KeyError(f"Job not found: {job_id}")
        if include_log_tail:
            record["log_tail"] = self.read_log_tail(job_id, max_bytes=max_log_bytes)
        return record

    def list_jobs(
        self,
        *,
        session_id: str | None = None,
        queue: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List persisted jobs newest-first with optional session/queue filters."""
        if session_id is not None:
            validate_identifier(session_id, "session_id")
        if queue is not None and queue not in VALID_QUEUES:
            raise ValueError(f"Unsupported queue filter: {queue!r}")

        records: list[dict[str, Any]] = []
        with self._lock:
            seen: set[str] = set()
            for jid, rec in self._jobs.items():
                records.append(self._public_view(rec))
                seen.add(jid)
        for path in self.jobs_dir.glob("*.json"):
            jid = path.stem
            if jid in seen:
                continue
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(rec, dict) and rec.get("job_id") == jid:
                records.append(rec)

        if session_id is not None:
            records = [r for r in records if r.get("session_id") == session_id]
        if queue is not None:
            records = [r for r in records if r.get("queue") == queue]

        records.sort(key=lambda r: str(r.get("created_at_utc", "")), reverse=True)
        return records[: max(1, int(limit))]

    def read_log_tail(self, job_id: str, *, max_bytes: int = DEFAULT_MAX_LOG_TAIL_BYTES) -> str:
        """Read at most the trailing ``max_bytes`` of a job's log file."""
        log_path = self._job_log_path(job_id)
        if not log_path.is_file():
            return ""
        limit = max(256, min(int(max_bytes), 512_000))
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if size > limit:
                fh.seek(size - limit)
            data = fh.read(limit)
        return data.decode("utf-8", errors="replace")

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel a queued or running job (escalating SIGTERM -> SIGKILL if running)."""
        proc_to_kill: subprocess.Popen[bytes] | None = None
        with self._lock:
            record = self.get(job_id)
            if record["status"] in TERMINAL_STATUSES:
                return {"job_id": job_id, "status": record["status"]}
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            live = self._jobs.get(job_id)
            if live is not None and live["status"] == "queued":
                live["status"] = "cancelled"
                live["finished_at_utc"] = utc_now_iso()
                self._persist(live)
                self._cancel_events.pop(job_id, None)
                return {"job_id": job_id, "status": "cancelled"}
            proc_to_kill = self._active_procs.get(job_id)

        if proc_to_kill is not None:
            self._terminate_process_group(proc_to_kill)
            # Give worker thread a brief window to persist terminal state.
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                cur = self.get(job_id)
                if cur["status"] in TERMINAL_STATUSES:
                    return {"job_id": job_id, "status": cur["status"]}
                time.sleep(0.02)

        return {"job_id": job_id, "status": self.get(job_id)["status"]}

    def wait_for(self, job_id: str, *, timeout: float = 30.0) -> dict[str, Any]:
        """Block until ``job_id`` reaches a terminal status (primarily for tests/CLI)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rec = self.get(job_id)
            if rec["status"] in TERMINAL_STATUSES:
                return rec
            time.sleep(0.02)
        raise TimeoutError(f"Timed out waiting for job {job_id}")

    def close(self) -> None:
        """Cancel active jobs and shut down worker pools cleanly."""
        with self._lock:
            self._closed = True
            active_ids = list(self._cancel_events.keys())
            for ev in self._cancel_events.values():
                ev.set()
            procs = list(self._active_procs.values())
        for proc in procs:
            self._terminate_process_group(proc)
        for jid in active_ids:
            with self._lock:
                rec = self._jobs.get(jid)
                if rec is not None and rec["status"] == "queued":
                    rec["status"] = "cancelled"
                    rec["finished_at_utc"] = utc_now_iso()
                    self._persist(rec)
                    self._cancel_events.pop(jid, None)
        self._gpu_pool.shutdown(wait=True, cancel_futures=True)
        self._cpu_pool.shutdown(wait=True, cancel_futures=True)
