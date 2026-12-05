"""Durable local experiment jobs and API contracts, using a controllable CPU-free engine."""
import copy
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "explorer"))
from weight_api import WeightExperiments, install_weight_routes


REQUEST = {"edits": [{"layer": 0, "n": 1, "projection": "down", "scale": 0}],
           "prompts": [{"label": "saved input", "text": "a local test"}],
           "chat": False, "max_tokens": 128, "max_new": 0}


class ControlledEngine:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.failure = None

    def validate_request(self, request):
        if not isinstance(request, dict) or not request.get("prompts"):
            raise ValueError("Provide prompts")
        return copy.deepcopy(request)

    def evaluate(self, request, cancel=None):
        self.calls += 1
        self.started.set()
        while not self.release.wait(0.005):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("cancelled")
        if self.failure is not None:
            raise self.failure
        return {"model": "local-test-model", "revision": "pinned-test-revision", "method": "test overlay",
                "edits": request["edits"], "summary": {"mean_kl": 0.1},
                "prompts": [{"label": "saved input", "tokens": ["a", "local", "test"], "token_count": 3,
                             "metrics": {"mean_kl": 0.1}, "layers": [{"layer": 0, "relative_rms": [0, 0.1, 0.2]}]}]}

    def inspect(self, layer, n, projection="down", bins=40):
        if layer < 0 or n < 0:
            raise ValueError("invalid neuron")
        return {"layer": layer, "n": n, "projection": projection, "histogram": {"edges": [0, 1], "counts": [4]}}

    def connection(self, source, target, edits):
        if source["layer"] >= target["layer"]:
            raise ValueError("source must be earlier")
        return {"source": source, "target": target, "edits": edits, "before": {"gate_dot": 0.25}}


def await_terminal(service, identifier, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = service.get(identifier)
        if job["status"] in {"complete", "error", "cancelled", "interrupted"}:
            return job
        time.sleep(0.005)
    raise AssertionError(f"Experiment stayed active: {service.get(identifier)}")


class WeightExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = ControlledEngine()
        self.service = WeightExperiments(self.engine, self.tmp.name)
        self.addCleanup(self.stop)

    def stop(self):
        self.engine.release.set()
        self.service.close()
        self.service._pool.shutdown(wait=True, cancel_futures=True)

    def test_completed_job_persists_inputs_results_and_provenance(self):
        queued = self.service.submit(REQUEST)
        self.assertEqual(queued["status"], "queued")
        self.assertTrue(self.engine.started.wait(1))
        self.assertEqual(self.service.get(queued["id"])["status"], "running")
        self.engine.release.set()
        job = await_terminal(self.service, queued["id"])
        self.assertEqual(job["status"], "complete")
        self.assertEqual(job["request"], REQUEST)
        self.assertEqual(job["result"]["revision"], "pinned-test-revision")
        self.assertIn("python", job["provenance"])
        self.assertIn("weight_lab.py_sha256", job["provenance"])
        self.assertIn("finished_at", job)
        persisted = json.loads((Path(self.tmp.name) / (job["id"] + ".json")).read_text())
        self.assertEqual(persisted, job)
        restored = WeightExperiments(ControlledEngine(), self.tmp.name)
        try:
            self.assertEqual(restored.get(job["id"]), job)
            history = restored.history()
            self.assertEqual(history[0]["id"], job["id"])
            self.assertEqual(history[0]["prompt_count"], 1)
            compact = restored.get(job["id"], compact=True)
            self.assertTrue(compact["result"]["details_saved"])
            self.assertNotIn("layers", compact["result"]["prompts"][0])
            self.assertIn("layers", restored.get(job["id"])["result"]["prompts"][0])
        finally:
            restored.close()

    def test_running_and_queued_jobs_cancel_without_running_queued_work(self):
        running = self.service.submit(REQUEST)["id"]
        self.assertTrue(self.engine.started.wait(1))
        queued = self.service.submit(REQUEST)["id"]
        self.assertEqual(self.service.cancel(queued)["status"], "cancelled")
        self.assertIn("finished_at", self.service.get(queued))
        self.service.cancel(running)
        self.assertEqual(await_terminal(self.service, running)["status"], "cancelled")
        self.service._pool.shutdown(wait=True)
        self.assertEqual(self.engine.calls, 1)
        self.assertEqual(self.service.get(queued)["status"], "cancelled")
        self.assertFalse(self.service._events)

    def test_bound_counts_running_plus_queued_experiments(self):
        jobs = [self.service.submit(REQUEST) for _ in range(4)]
        self.assertTrue(self.engine.started.wait(1))
        with self.assertRaises(OverflowError):
            self.service.submit(REQUEST)
        self.assertEqual(len(list(Path(self.tmp.name).glob("*.json"))), 4)
        self.assertEqual(len({j["id"] for j in jobs}), 4)

    def test_queued_cancellation_immediately_frees_capacity(self):
        running = self.service.submit(REQUEST)["id"]
        self.assertTrue(self.engine.started.wait(1))
        queued = [self.service.submit(REQUEST)["id"] for _ in range(3)]
        self.service.cancel(queued[0])
        replacement = self.service.submit(REQUEST)["id"]
        self.assertNotIn(queued[0], self.service._events)
        self.assertEqual(len(self.service._events), 4)
        self.assertIn(running, self.service._events)
        self.assertIn(replacement, self.service._events)

    def test_completed_memory_cache_is_bounded_without_losing_history(self):
        self.engine.release.set()
        identifiers = []
        for _ in range(20):
            identifier = self.service.submit(REQUEST)["id"]
            identifiers.append(identifier)
            await_terminal(self.service, identifier)
        self.assertEqual(len(self.service._jobs), 16)
        self.assertNotIn(identifiers[0], self.service._jobs)
        self.assertEqual(self.service.get(identifiers[0])["status"], "complete")
        self.assertEqual(len(self.service.history()), 20)

    def test_validation_precedes_queue_creation_and_mutation(self):
        with self.assertRaises(ValueError):
            self.service.submit({"prompts": []})
        self.assertFalse(self.service._jobs)
        self.assertFalse(list(Path(self.tmp.name).iterdir()))
        self.assertEqual(self.engine.calls, 0)
        request = copy.deepcopy(REQUEST)
        identifier = self.service.submit(request)["id"]
        request["prompts"][0]["text"] = "changed after submission"
        self.assertEqual(self.service.get(identifier)["request"], REQUEST)

    def test_invalid_identifiers_cannot_escape_experiment_directory(self):
        for identifier in ("../private", "a" * 31, "A" * 32, "a" * 32 + ".json", None, 1):
            with self.subTest(identifier=identifier):
                with self.assertRaises(KeyError):
                    self.service.get(identifier)
        with self.assertRaises(KeyError):
            self.service.get("0" * 32)

    def test_previous_active_jobs_become_interrupted_on_restart(self):
        for index, status in enumerate(("queued", "running", "cancelling")):
            identifier = str(index) * 32
            record = {"id": identifier, "status": status, "request": REQUEST, "created_at": "2026-11-06T00:00:00Z"}
            (Path(self.tmp.name) / (identifier + ".json")).write_text(json.dumps(record))
        restored = WeightExperiments(ControlledEngine(), self.tmp.name)
        try:
            for index in range(3):
                record = restored.get(str(index) * 32)
                self.assertEqual(record["status"], "interrupted")
                self.assertIn("finished_at", record)
                self.assertIn("stopped", record["error"])
                self.assertEqual(record["request"], REQUEST)
        finally:
            restored.close()

    def test_second_reader_preserves_work_owned_by_a_live_process(self):
        identifier = self.service.submit(REQUEST)["id"]
        self.assertTrue(self.engine.started.wait(1))
        filename = Path(self.tmp.name) / (identifier + ".json")
        before = json.loads(filename.read_text())
        self.assertEqual(before["status"], "running")
        self.assertGreater(before["owner"]["pid"], 0)
        observer = WeightExperiments(ControlledEngine(), self.tmp.name)
        try:
            self.assertEqual(observer.get(identifier)["status"], "running")
            self.assertEqual(json.loads(filename.read_text()), before)
            self.assertFalse(observer._events)
        finally:
            observer.close()
        self.assertEqual(self.service.get(identifier)["status"], "running")
        self.engine.release.set()
        terminal = await_terminal(self.service, identifier)
        self.assertEqual(terminal["status"], "complete")
        self.assertIn("finished_at", terminal)
        self.assertEqual(json.loads(filename.read_text()), terminal)

    def test_engine_failure_is_terminal_and_preserves_the_request(self):
        self.engine.failure = ValueError("expected test failure")
        self.engine.release.set()
        with self.assertLogs("weight_api", level="ERROR"):
            identifier = self.service.submit(REQUEST)["id"]
            job = await_terminal(self.service, identifier)
        self.assertEqual(job["status"], "error")
        self.assertEqual(job["error"], "expected test failure")
        self.assertEqual(job["request"], REQUEST)
        self.assertFalse(self.service._events)


class WeightHTTPTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = ControlledEngine()
        app = FastAPI()
        with patch("weight_api.WeightLab", return_value=self.engine):
            self.service = install_weight_routes(app, object(), self.tmp.name)
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.stop)

    def stop(self):
        self.engine.release.set()
        self.client.__exit__(None, None, None)
        self.service._pool.shutdown(wait=True, cancel_futures=True)

    def test_inspection_connection_and_malformed_requests(self):
        response = self.client.get("/api/weights/inspect", params={"layer": 1, "n": 2, "projection": "up"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["projection"], "up")
        self.assertEqual(self.client.get("/api/weights/inspect?layer=-1&n=0").status_code, 400)
        source, target = {"layer": 0, "n": 2}, {"layer": 1, "n": 3}
        response = self.client.post("/api/weights/connection", json={"source": source, "target": target})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["before"]["gate_dot"], 0.25)
        for path in ("/api/weights/connection", "/api/weights/evaluate"):
            self.assertEqual(self.client.post(path, content="{bad").status_code, 400)
            self.assertEqual(self.client.post(path, json=[]).status_code, 400)
            self.assertEqual(self.client.post(path, content=b"x" * 128001).status_code, 413)
        self.assertEqual(self.client.post("/api/weights/connection", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/weights/evaluate", json={}).status_code, 400)
        self.assertEqual(self.client.get("/api/weights/jobs/not-an-id").status_code, 404)
        self.assertEqual(self.client.get("/api/weights/experiments/" + "0" * 32).status_code, 404)

    def test_evaluate_poll_export_history_and_cancel_routes(self):
        response = self.client.post("/api/weights/evaluate", json=REQUEST)
        self.assertEqual(response.status_code, 202)
        identifier = response.json()["id"]
        self.assertEqual(response.json()["status"], "queued")
        self.assertTrue(self.engine.started.wait(1))
        running = self.client.get(f"/api/weights/jobs/{identifier}").json()
        self.assertEqual(running["status"], "running")
        self.engine.release.set()
        await_terminal(self.service, identifier)
        export = self.client.get(f"/api/weights/experiments/{identifier}").json()
        self.assertEqual(export["request"], REQUEST)
        self.assertEqual(export["result"]["model"], "local-test-model")
        self.assertIn("provenance", export)
        self.assertEqual(self.client.get("/api/weights/experiments").json()["experiments"][0]["id"], identifier)
        self.assertEqual(self.client.post(f"/api/weights/jobs/{identifier}/cancel").json()["status"], "complete")


if __name__ == "__main__":
    unittest.main()
