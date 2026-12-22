"""Minimal IonQ REST client (API v0.4) and an offline fake with a simulated queue.

Only what the two-phase pipeline (qaio.qpu) needs: create a job, read its status, download its
probabilities, cancel, list. No call ever waits for a job to finish.

Reference: https://docs.ionq.com (v0.4; read 2026-11-18). Points still to VERIFY on IonQ's simulator
before any QPU use (the rehearsal run does this): rotation units (assumed radians for qis gates),
zz convention, result format of the probabilities endpoint, and the API base URL of QuantumBasel's
Swiss instance (console cloud.ch.ionq.com; the public API is https://api.ionq.co/v0.4).

The API key is read from an environment variable at call time and never stored, logged or printed.
"""
from __future__ import annotations

import itertools
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_API_BASE = "https://api.ionq.co/v0.4"
TERMINAL = ("completed", "failed", "canceled")
STATUSES = ("submitted", "ready", "started") + TERMINAL


class IonQError(RuntimeError):
    pass


class IonQClient:
    def __init__(self, api_base: str = DEFAULT_API_BASE, key_env: str = "IONQ_API_KEY",
                 max_retries: int = 5, timeout: float = 60.0):
        self.api_base = api_base.rstrip("/")
        self.key_env = key_env
        self.max_retries = max_retries
        self.timeout = timeout

    def __repr__(self) -> str:  # never show the key
        return f"IonQClient(api_base={self.api_base!r}, key_env={self.key_env!r})"

    def _key(self) -> str:
        key = os.environ.get(self.key_env)
        if not key:
            raise IonQError(f"environment variable {self.key_env} is not set")
        return key

    def _request(self, method: str, path: str, body: dict | None = None):
        url = f"{self.api_base}{path}"
        data = None if body is None else json.dumps(body).encode()
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=data, method=method)
            req.add_header("Authorization", f"apiKey {self._key()}")
            req.add_header("Accept", "application/json")
            if data is not None:
                req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    txt = r.read().decode()
                    return json.loads(txt) if txt else {}
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:500]
                # retry only where a retry cannot create a duplicate job
                if e.code in (429, 502, 503) and (method == "GET" or e.code == 429):
                    time.sleep(min(60, 2 ** attempt))
                    continue
                raise IonQError(f"{method} {path}: HTTP {e.code}: {msg}") from None
            except urllib.error.URLError as e:
                if method == "GET":
                    time.sleep(min(60, 2 ** attempt))
                    continue
                # a POST that may or may not have reached IonQ: never retry blindly
                raise IonQError(f"{method} {path}: {e.reason} (job may or may not exist; run 'reconcile')") from None
        raise IonQError(f"{method} {path}: gave up after {self.max_retries} attempts")

    # -- API -----------------------------------------------------------------------------------
    def create_job(self, payload: dict) -> dict:
        return self._request("POST", "/jobs", payload)

    def get_job(self, job_id: str) -> dict:
        return self._request("GET", f"/jobs/{job_id}")

    def get_probabilities(self, job_id: str) -> dict:
        return self._request("GET", f"/jobs/{job_id}/results/probabilities")

    def cancel_job(self, job_id: str) -> dict:
        return self._request("PUT", f"/jobs/{job_id}/status/cancel")

    def list_jobs(self, limit: int = 1000) -> list[dict]:
        jobs, nxt = [], None
        while True:
            q = f"/jobs?limit={min(limit, 1000)}" + (f"&next={nxt}" if nxt else "")
            r = self._request("GET", q)
            jobs += r.get("jobs", [])
            nxt = r.get("next")
            if not nxt or len(jobs) >= limit:
                return jobs


class FakeIonQ:
    """Offline stand-in with IonQ's interface. Each job needs `delay` status polls before it
    completes (simulating a queue); results are exact probabilities from the local simulator.
    Used by the tests and by `--fake` runs; it never touches the network."""

    def __init__(self, delay: int = 1, fail_ids: tuple[str, ...] = ()):
        self.delay = delay
        self.fail_ids = set(fail_ids)
        self.jobs: dict[str, dict] = {}
        self.polls: dict[str, int] = {}
        self._ids = itertools.count()
        self.created = 0

    def create_job(self, payload: dict) -> dict:
        from qaio.qpu_circuits import simulate_gates
        jid = f"fake-{next(self._ids):06d}"
        inp = payload["input"]
        self.jobs[jid] = {"id": jid, "status": "submitted", "name": payload.get("name"),
                          "backend": payload["backend"], "metadata": payload.get("metadata", {}),
                          "probs": simulate_gates(inp["circuit"], inp["qubits"])}
        self.polls[jid] = 0
        self.created += 1
        return {"id": jid, "status": "submitted"}

    def get_job(self, job_id: str) -> dict:
        j = self.jobs[job_id]
        if j["status"] not in TERMINAL:
            self.polls[job_id] += 1
            if j["metadata"].get("circuit_id") in self.fail_ids:
                j["status"] = "failed"
            elif self.polls[job_id] > self.delay:
                j["status"] = "completed"
            else:
                j["status"] = "ready" if self.polls[job_id] == 1 else "started"
        return {k: v for k, v in j.items() if k != "probs"}

    def get_probabilities(self, job_id: str) -> dict:
        assert self.jobs[job_id]["status"] == "completed"
        return dict(self.jobs[job_id]["probs"])

    def cancel_job(self, job_id: str) -> dict:
        if self.jobs[job_id]["status"] not in TERMINAL:
            self.jobs[job_id]["status"] = "canceled"
        return {"id": job_id, "status": self.jobs[job_id]["status"]}

    def list_jobs(self, limit: int = 1000) -> list[dict]:
        return [{k: v for k, v in j.items() if k != "probs"} for j in self.jobs.values()][:limit]
