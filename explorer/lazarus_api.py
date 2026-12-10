"""Saved Lazarus jobs and read-only artifacts, served by the local explorer."""
import asyncio
import json
from pathlib import Path
import re

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from lazarus import LazarusLab
from weight_api import WeightExperiments


def install_lazarus_routes(app, runtime, directory):
    directory = Path(directory)
    service = WeightExperiments(LazarusLab(runtime, directory), directory/"jobs")
    app.state.lazarus_experiments = service

    def report_path(identifier, name="report.json"):
        if not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise HTTPException(404, "Run not found")
        path = directory/identifier/name
        if not path.is_file():
            raise HTTPException(404, "Artifact not found")
        return path

    @app.post("/api/lazarus/run")
    async def run(request: Request):
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw)+len(chunk) > 32_000_000:
                raise HTTPException(413, "Dataset exceeds 32 MB")
            raw.extend(chunk)
        try:
            return JSONResponse(service.submit(json.loads(raw)), status_code=202)
        except OverflowError as error:
            raise HTTPException(429, str(error)) from error
        except (ValueError, TypeError) as error:
            raise HTTPException(400, str(error)) from error

    @app.get("/api/lazarus/jobs/{identifier}")
    async def job(identifier: str):
        try:
            return service.get(identifier)
        except KeyError:
            raise HTTPException(404, "Job not found") from None

    @app.post("/api/lazarus/jobs/{identifier}/cancel")
    async def cancel(identifier: str):
        try:
            return service.cancel(identifier)
        except KeyError:
            raise HTTPException(404, "Job not found") from None

    @app.get("/api/lazarus/runs")
    async def runs():
        def read():
            results = []
            for path in sorted(directory.glob("*/report.json"), key=lambda p: p.stat().st_mtime):
                r = json.loads(path.read_text())
                results.append({k:r.get(k) for k in ("id", "model", "revision", "layer", "neurons", "payload", "trigger","trigger_spec","experts","payload_placement", "summary")})
            return results
        return {"runs": await asyncio.to_thread(read)}

    @app.get("/api/lazarus/runs/{identifier}")
    async def report(identifier: str):
        return FileResponse(report_path(identifier), media_type="application/json")

    @app.get("/api/lazarus/runs/{identifier}/artifacts/{name}")
    async def artifact(identifier: str, name: str):
        if name not in {"report.json", "config.json", "provenance.json", "selection.json", "trajectories.json", "implementation.py", "patch.safetensors", "analytic.safetensors", "refined.safetensors", "validation_outputs.json", "detector_features.jsonl", "replay.json", "summary.png"}:
            raise HTTPException(404, "Artifact not found")
        return FileResponse(report_path(identifier, name), filename=name)

    @app.on_event("shutdown")
    def shutdown():
        service.close()

    return service
