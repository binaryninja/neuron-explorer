"""Local, serialized weight experiments with durable results and cooperative cancellation."""
import asyncio
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from weight_lab import WeightLab

log = logging.getLogger(__name__)
TERMINAL = {"complete", "error", "cancelled", "interrupted"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _process_start(pid):
    try:
        # Linux start ticks disambiguate reused process IDs.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _owner_alive(owner):
    if not isinstance(owner, dict) or type(owner.get("pid")) is not int or owner["pid"] <= 0:
        return False
    if owner.get("start") is not None:
        return _process_start(owner["pid"]) == owner["start"]
    try:
        os.kill(owner["pid"], 0)
        return True
    except PermissionError:
        return True  # Cannot establish that the owner stopped.
    except ProcessLookupError:
        return False


def compact_result(result):
    return {**{k: result[k] for k in ("model", "revision", "method", "edits", "summary") if k in result},
            "prompts": [{k: p[k] for k in ("label", "token_count", "metrics", "next_tokens",
                                           "baseline_output", "edited_output") if k in p}
                        for p in result.get("prompts", [])], "details_saved": True}


class WeightExperiments:
    def __init__(self, engine, directory):
        self.engine, self.directory = engine, Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs = {}
        self._events = {}
        self._closed = False
        self._owner = {"pid": os.getpid(), "start": _process_start(os.getpid())}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="weight-experiment")
        self.provenance = {"python": platform.python_version()}
        for package in ("torch", "transformers", "flashinfer-python"):
            try:
                self.provenance[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        for filename in ("weight_lab.py", "runtime.py", "nvfp4.py"):
            path = Path(__file__).with_name(filename)
            if path.exists():
                self.provenance[filename + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        # Recover only work whose process actually stopped. A second reader or
        # server using the same cache must not relabel another live job.
        for path in self.directory.glob("*.json"):
            try:
                record = json.loads(path.read_text())
                if record.get("status") not in TERMINAL and not _owner_alive(record.get("owner")):
                    record.update(status="interrupted", error="Server stopped before this experiment finished.",
                                  finished_at=_now())
                    self._persist(record)
            except (OSError, ValueError, KeyError):
                log.warning("Cannot read experiment %s", path.name)

    def _path(self, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise KeyError("Experiment not found")
        return self.directory / (identifier + ".json")

    def _persist(self, job):
        path = self._path(job["id"])
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job, ensure_ascii=False, allow_nan=False))
        temporary.replace(path)

    def submit(self, request):
        request = self.engine.validate_request(request)
        with self._lock:
            if self._closed:
                raise RuntimeError("The research service is shutting down")
            if len(self._events) >= 4:
                raise OverflowError("Four experiments are already queued or running. Wait or cancel one.")
            identifier = uuid.uuid4().hex
            job = {"id": identifier, "status": "queued", "created_at": _now(), "request": request,
                   "provenance": self.provenance, "owner": self._owner}
            self._persist(job)
            self._jobs[identifier] = job
            self._events[identifier] = threading.Event()
            self._pool.submit(self._run, identifier)
            return {"id": identifier, "status": "queued", "created_at": job["created_at"]}

    def _run(self, identifier):
        with self._lock:
            if identifier not in self._events:
                return  # cancelled while queued, already finalized and saved
            job, cancel = self._jobs[identifier], self._events[identifier]
            job.update(status="running", started_at=_now())
        outcome, result, message = "cancelled", None, None
        try:
            if cancel.is_set():
                raise InterruptedError("Experiment cancelled")
            with self._lock:
                self._persist(job)
            result = self.engine.evaluate(job["request"], cancel=cancel)
            outcome = "complete"
        except InterruptedError:
            outcome = "cancelled"
        except Exception as error:
            log.exception("Weight experiment %s failed", identifier)
            outcome, message = "error", str(error)
        finally:
            with self._lock:
                job.update(status="cancelled" if cancel.is_set() else outcome, finished_at=_now())
                if job["status"] == "complete":
                    job["result"] = result
                elif message and job["status"] == "error":
                    job["error"] = message
                try:
                    self._persist(job)
                except (OSError, ValueError) as error:
                    job.pop("result", None)
                    job.update(status="error", error=f"Could not save experiment: {error}")
                    log.exception("Cannot save weight experiment %s", identifier)
                    try:
                        self._persist(job)
                    except (OSError, ValueError):
                        pass  # get() still reports the persistence failure in this process
                self._events.pop(identifier, None)
                self._trim()

    def _trim(self):
        completed = [key for key, value in self._jobs.items() if value["status"] in TERMINAL]
        for key in completed[:-16]:
            self._jobs.pop(key)

    def get(self, identifier, compact=False):
        path = self._path(identifier)
        with self._lock:
            if identifier in self._jobs:
                job = dict(self._jobs[identifier])
            elif path.is_file():
                job = json.loads(path.read_text())
            else:
                raise KeyError("Experiment not found")
        if compact and "result" in job:
            job["result"] = compact_result(job["result"])
        return job

    def cancel(self, identifier):
        with self._lock:
            job = self.get(identifier, compact=True)
            if identifier in self._events:
                self._events[identifier].set()
                current = self._jobs[identifier]
                current["status"] = "cancelled" if current["status"] == "queued" else "cancelling"
                if current["status"] == "cancelled":
                    current["finished_at"] = _now()
                    self._events.pop(identifier)
                self._persist(current)
                job = current
                self._trim()
            return {"id": identifier, "status": job["status"]}

    def history(self):
        records = []
        for path in self.directory.glob("*.json"):
            try:
                job = self.get(path.stem, compact=True)
                request, result = job.get("request", {}), job.get("result", {})
                records.append({"id": job["id"], "status": job["status"], "created_at": job["created_at"],
                                "model": result.get("model"), "summary": result.get("summary", {}),
                                "prompt_count": len(request.get("prompts", [])), "edit_count": len(request.get("edits", []))})
            except (OSError, ValueError, KeyError):
                continue
        return sorted(records, key=lambda r: r["created_at"], reverse=True)

    def close(self):
        with self._lock:
            self._closed = True
            for identifier, cancel in self._events.items():
                cancel.set()
                job = self._jobs[identifier]
                job.update(status="cancelled" if job["status"] == "queued" else "cancelling")
                if job["status"] == "cancelled":
                    job["finished_at"] = _now()
                self._persist(job)
        self._pool.shutdown(wait=False, cancel_futures=True)


def install_weight_routes(app, runtime, directory):
    engine = WeightLab(runtime)
    service = WeightExperiments(engine, directory)
    app.state.weight_experiments = service

    async def body(request):
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 128_000:
                raise HTTPException(413, "Experiment request is too large")
            raw.extend(chunk)
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(400, "Expected a JSON object") from None
        if not isinstance(value, dict):
            raise HTTPException(400, "Expected a JSON object")
        return value

    def fail(error):
        if isinstance(error, KeyError):
            raise HTTPException(404, "Experiment not found") from error
        if isinstance(error, OverflowError):
            raise HTTPException(429, str(error)) from error
        if isinstance(error, (ValueError, TypeError, IndexError)):
            raise HTTPException(400, str(error)) from error
        raise HTTPException(503, str(error)) from error

    @app.get("/api/weights/inspect")
    async def inspect(layer: int, n: int, projection: str = "down", bins: int = 40):
        try:
            return await asyncio.to_thread(engine.inspect, layer, n, projection, bins)
        except Exception as error:
            fail(error)

    @app.post("/api/weights/connection")
    async def connection(request: Request):
        value = await body(request)
        try:
            if "source" not in value or "target" not in value:
                raise ValueError("source and target neurons are required")
            return await asyncio.to_thread(engine.connection, value["source"], value["target"], value.get("edits", []))
        except Exception as error:
            fail(error)

    @app.post("/api/weights/evaluate")
    async def evaluate(request: Request):
        value = await body(request)
        try:
            return JSONResponse(service.submit(value), status_code=202)
        except Exception as error:
            fail(error)

    @app.get("/api/weights/jobs/{identifier}")
    @app.get("/api/weights/experiments/{identifier}")
    async def get(identifier: str, compact: bool = False):
        try:
            return service.get(identifier, compact)
        except Exception as error:
            fail(error)

    @app.post("/api/weights/jobs/{identifier}/cancel")
    async def cancel(identifier: str):
        try:
            return service.cancel(identifier)
        except Exception as error:
            fail(error)

    @app.get("/api/weights/experiments")
    async def history():
        return {"experiments": await asyncio.to_thread(service.history)}

    @app.on_event("shutdown")
    def stop_experiments():
        service.close()

    return service
