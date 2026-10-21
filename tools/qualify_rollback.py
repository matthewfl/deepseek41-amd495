#!/usr/bin/env python3
"""Manually qualify one explicit expert rollback through the loopback admin API.

Queues at most one rollback, never chooses an expert or retries the mutation.
Published means the server reports its durable commit complete; this tool does
not restart the server or claim cold-restart restoration evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from qualify_learning import save


def request_json(url: str, method: str, body: dict | None, timeout: float) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = Request(url, data=data, method=method,
                      headers={"Content-Type": "application/json"} if data else {})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def artifact_id(value) -> str:
    if not isinstance(value, str) or (value and not re.fullmatch(r"[0-9a-f]{64}", value)):
        raise ValueError("invalid expert artifact identity")
    return value  # Empty is the canonical baseline, not an unspecified target.


def check_metrics(value: dict) -> None:
    backend = value["backend"]
    maintenance, memory = backend["maintenance"], backend["memory"]
    if not value["readiness"]["ready"] or maintenance["poisoned"] or maintenance["stopping"]:
        raise ValueError("server is not ready or is stopping/poisoned")
    if maintenance["sampler_failed"]:
        raise ValueError("server sampler failed")
    if not memory["sample_valid"] or not 0 <= memory["sample_age_ms"] <= 2500:
        raise ValueError("server memory telemetry is missing or stale")
    if memory["process_swap_bytes"] != 0:
        raise ValueError("server process has swapped memory")


def qualify(url: str, layer: int, expert: int, seconds: float = 600, poll_seconds: float = 1,
            *, request=request_json, clock=time.monotonic, sleep=time.sleep) -> dict:
    endpoint = urlsplit(url)
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or not endpoint.port
            or endpoint.username or endpoint.password or endpoint.path not in ("", "/")
            or endpoint.query or endpoint.fragment):
        raise ValueError("use a bare http://127.0.0.1:PORT loopback origin")
    if not 0 <= layer < 40 or not 0 <= expert < 384:
        raise ValueError("explicit DS41 layer0..39 and expert0..383 required")
    if not 0 < seconds <= 600 or not 0 < poll_seconds <= 30:
        raise ValueError("deadline must be(0,600] and polling interval(0,30] seconds")
    url = url.rstrip("/")
    started = clock()
    end = started + seconds
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "url": url,
              "layer": layer, "expert": expert, "deadline_s": seconds,
              "qualification_status": "inconclusive", "observations": [],
              "scope": "one explicit rollback, durable terminal status and resident selection; no restart proof"}

    def call(path, method="GET", body=None):
        remaining = end - clock()
        if remaining <= 0:
            raise TimeoutError("rollback qualification deadline reached")
        return request(url + path, method, body, min(30, remaining))

    def health_snapshot():
        health = call("/health")
        ready = call("/ready")
        metrics = call("/metrics")
        snapshot = {"elapsed_s": clock() - started, "health": health,
                    "readiness": ready, "metrics": metrics}
        result["observations"].append(snapshot)
        if health.get("status") != "ok" or ready.get("ready") is not True:
            raise ValueError("health or readiness check failed")
        check_metrics(metrics)

    try:
        health_snapshot()
        before = call(f"/admin/experts/{layer}/{expert}")
        result["before"] = before
        if before.get("layer") != layer or before.get("expert") != expert:
            raise ValueError("expert response binding mismatch")
        version = before["version"]
        if type(version) is not int or not 0 <= version <= (1 << 64) - 1:
            raise ValueError("invalid initial expert version")
        artifact_id(before["current_id"])
        target = artifact_id(before["previous_id"])
        result["recorded_target_id"] = target
        if before.get("rollback_available") is not True:
            raise ValueError("explicit expert has no recorded rollback target")
        # Never retry this POST: a transport error may leave an accepted operation.
        result["mutation_attempted"] = True
        operation = call("/admin/experts/rollback", "POST",
                         {"layer": layer, "expert": expert, "expected_version": version})
        result["accepted_operation"] = operation
        operation_id = operation["operation"]
        if type(operation_id) is not int or operation_id <= 0:
            raise ValueError("rollback was not assigned a valid operation")
        while True:
            result.setdefault("operations", []).append({"elapsed_s": clock() - started,
                                                       "status": operation})
            if (operation.get("operation") != operation_id or operation.get("layer") != layer
                    or operation.get("expert") != expert or operation.get("expected_version") != version
                    or artifact_id(operation.get("target_id")) != target):
                raise ValueError("rollback operation identity/target mismatch")
            state = operation.get("state")
            if state in {"cancelled", "stale", "failed"}:
                raise ValueError(f"rollback terminal state: {state}")
            if state == "published":
                after = call(f"/admin/experts/{layer}/{expert}")
                result["after"] = after
                health_snapshot()
                if (after.get("layer") != layer or after.get("expert") != expert
                        or artifact_id(after.get("current_id")) != target
                        or type(after.get("version")) is not int or after["version"] <= version):
                    raise ValueError("published status lacks the recorded resident target/version advance")
                result["qualification_status"] = "complete"
                result["stopped_reason"] = "durable_publication_and_resident_target_observed"
                break
            if state not in {"queued", "loading", "capacity_deferred", "ready", "persisting"}:
                raise ValueError("unknown rollback operation state")
            health_snapshot()
            remaining = end - clock()
            if remaining <= 0:
                raise TimeoutError("rollback qualification deadline reached")
            sleep(min(poll_seconds, remaining))
            operation = call(f"/admin/experts/rollback/{operation_id}")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        result["error"] = str(exc)
        result["stopped_reason"] = "deadline_reached" if isinstance(exc, TimeoutError) else "qualification_error"
    result["elapsed_s"] = clock() - started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8142")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--expert", type=int, required=True)
    parser.add_argument("--deadline", type=float, default=600)
    parser.add_argument("--poll-seconds", type=float, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = qualify(args.url, args.layer, args.expert, args.deadline, args.poll_seconds)
    except ValueError as exc:
        parser.error(str(exc))
    save(args.output, result)
    print(json.dumps({key: result.get(key) for key in
                      ("qualification_status", "stopped_reason", "error", "elapsed_s")}, indent=2))
    return 0 if result["qualification_status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
