"""Send benchmark runs to Kite's evaluation service and read the results back.

Each job carries the request the operator prepared for one model on one task: the spec, its files and any
overrides, as `POST /v1/evaluations` takes them. The runner adds the benchmark's own seed base and episode
count, so every model gets the same starts, submits each job once (an idempotency key makes a retry safe),
waits for it, and turns its `task_success` metric into a Run.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from dataclasses import dataclass

from .draws import seed_base
from .spec import Run

API = "https://api.kiteml.com"
FINAL = {"succeeded", "failed", "canceled"}


class KiteEvaluations:
    """The two /v1/evaluations calls the runner needs, with the standard library only."""

    def __init__(self, api_key: str, base_url: str = API):
        self.api_key, self.base_url = api_key, base_url.rstrip("/")

    def _call(self, method: str, path: str, body: dict | None = None, key: str | None = None) -> dict:
        req = urllib.request.Request(self.base_url + path, method=method,
                                     data=None if body is None else json.dumps(body).encode())
        req.add_header("Authorization", f"Bearer {self.api_key}")
        req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("Idempotency-Key", key)
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)

    def create(self, body: dict, key: str) -> dict:
        return self._call("POST", "/v1/evaluations", body, key)

    def get(self, eval_id: str) -> dict:
        return self._call("GET", f"/v1/evaluations/{eval_id}")


@dataclass(frozen=True)
class Job:
    task: str
    model: str
    split: str  # practice or test
    episodes: int
    request: dict  # spec_yaml, spec_path, files, overrides, as /v1/evaluations takes them
    submission: str | None = None


def job_body(job: Job, version: str, secret: bytes | None = None) -> tuple[dict, str]:
    """The request with the benchmark's seed base and episode count, and its idempotency key."""
    seed = seed_base(version, job.task, job.split, secret)
    overrides = [*job.request.get("overrides", []), f"episodes.count={job.episodes}", f"episodes.seed_base={seed}"]
    body = {**job.request, "overrides": overrides, "label": f"frb {version} {job.split} {job.task} {job.model}"[:120]}
    identity = [version, job.task, job.model, job.submission, job.split, job.episodes, seed]
    return body, hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def run_jobs(client, jobs: list[Job], version: str, secret: bytes | None = None, poll_seconds: float = 30,
             sleep=time.sleep) -> tuple[list[Run], list[str]]:
    """Submit every job, wait for all of them, and return their runs and any errors."""
    pending = {}
    for job in jobs:
        body, key = job_body(job, version, secret)
        pending[client.create(body, key)["id"]] = job
    runs, errors = [], []
    while pending:
        for eval_id, job in list(pending.items()):
            ev = client.get(eval_id)
            if ev["status"] not in FINAL:
                continue
            del pending[eval_id]
            metrics = (ev.get("result") or {}).get("metrics", [])
            success = next((m for m in metrics if m["id"] == "task_success"), None)
            if ev["status"] != "succeeded" or success is None:
                message = (ev.get("error") or {}).get("message") or "no task_success metric"
                errors.append(f"{job.model} on {job.task} ({eval_id}): {ev['status']}, {message}")
                continue
            runs.append(Run(job.task, job.model, "twin", round(success["value"] * success["n"]), success["n"],
                            job.submission))
        if pending:
            sleep(poll_seconds)
    return runs, errors
