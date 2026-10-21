#!/usr/bin/env python3
"""Manually qualify idle expert learning on an already-running HTTP server.

No server restart, parameter changes, or synthetic activation injection. A rejected
candidate is a completed evaluation, not a failed qualification run. Publication
and persisted-artifact revalidation are reported separately from sampling/evaluation
evidence. Strict cold-restart qualification binds evidence to distinct local server
process identities and authenticated same-ID resident publication.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from urllib.request import urlopen
from urllib.parse import urlsplit

from benchmark import deadline, post, read_stream


@dataclass
class Evidence:
    sampling_observed: bool = False
    evaluation_observed: bool = False
    local_acceptance_observed: bool = False
    local_rejection_observed: bool = False
    candidate_queue_observed: bool = False
    compact_publication_observed: bool = False
    artifact_revalidation_observed: bool = False
    preexisting_artifact_revalidation_observed: bool = False
    revalidated_preexisting_candidate_ids: list[str] | None = None
    persisted_candidate_ids: list[str] | None = None
    distinct_cold_process_observed: bool = False
    published_preexisting_candidate_ids: list[str] | None = None


def server_identity(pid: int, url: str, proc: Path = Path("/proc")) -> dict:
    """Bind a local HTTP listener to an actual native process, including PID reuse."""
    target = proc / str(pid)
    if pid <= 1 or pid == os.getpid():
        raise ValueError("server PID must identify a different live process")
    endpoint = urlsplit(url)
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or not endpoint.port
            or endpoint.username or endpoint.password or endpoint.path not in ("", "/")
            or endpoint.query or endpoint.fragment):
        raise ValueError("process evidence requires a bare http://127.0.0.1:PORT origin")
    executable = (target / "exe").resolve(strict=True)
    if executable.name != "ds41-server":
        raise ValueError("server PID executable must be ds41-server")
    def start_ticks():
        value = (target / "stat").read_text()
        return int(value[value.rfind(")") + 2:].split()[19])
    before = start_ticks()
    sockets = set()
    for entry in (target / "fd").iterdir():
        try:
            sockets.add(entry.readlink().name)
        except OSError:
            continue
    owned = False
    for line in (target / "net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        address, port = fields[1].split(":")
        owned |= (fields[3] == "0A" and int(port, 16) == endpoint.port
                  and address in ("0100007F", "00000000")
                  and f"socket:[{fields[9]}]" in sockets)
    if not owned or before != start_ticks():
        raise ValueError("HTTP listener is not owned by a stable target process")
    return {"boot_id": (proc / "sys/kernel/random/boot_id").read_text().strip(),
            "pid": pid, "start_ticks": before, "executable": str(executable)}


def identity_key(value: dict) -> tuple:
    if not isinstance(value, dict):
        raise ValueError("prior qualification lacks a complete process identity")
    boot = value.get("boot_id")
    pid, ticks = value.get("pid"), value.get("start_ticks")
    if not isinstance(boot, str) or not boot or not isinstance(pid, int) or pid <= 1 or not isinstance(ticks, int) or ticks <= 0:
        raise ValueError("prior qualification lacks a complete process identity")
    return boot, pid, ticks


def expert_info(url: str, layer: int, expert: int, timeout: float) -> dict:
    with urlopen(f"{url}/admin/experts/{layer}/{expert}", timeout=timeout) as response:
        return json.load(response)


def publication_candidates(log: str, authenticated: set[str]) -> list[tuple[int, int, str]]:
    revalidated = set(re.findall(r"\[ds41-requantize\] restart=([0-9a-f]{64}) calibration=", log))
    return sorted({(int(layer), int(expert), candidate) for layer, expert, candidate in re.findall(
        r"\[ds41-requantize\] layer=(\d+) expert=(\d+) sidecar=([0-9a-f]{64}) queued=1\b", log)
        if candidate in authenticated & revalidated})


def prompt(index: int) -> str:
    topics = ("retrieval cache", "event journal", "index compaction", "batch scheduler",
              "replication queue", "checkpoint writer", "storage reader", "memory allocator")
    # Vary the beginning and numerical content, not just a trailing request ID:
    # identical activation bytes across cohorts are intentionally deduplicated.
    return (
        f"Analyze a {topics[index % len(topics)]} handling {113 + 17 * index} jobs per second "
        f"with {3 + index % 7} workers and a {19 + 11 * index} millisecond latency budget. "
        f"Its workload mixes {21 + index % 53} percent short reads with longer updates. "
        "The system uses bounded queues, asynchronous storage reads, reusable buffers, "
        "and explicit ownership. A foreground request must finish while background "
        "maintenance yields promptly. Explain how you would measure queue delay, "
        "memory pressure, cache reuse, and tail latency. Discuss one concrete failure "
        "scenario and a safe recovery procedure. Give a detailed practical answer "
        "with several distinct steps rather than a brief summary."
    )


def metrics(url: str, timeout: float) -> dict:
    with urlopen(url + "/metrics", timeout=timeout) as response:
        body = json.load(response)
    value = body.get("backend")
    if not isinstance(value, dict) or not isinstance(value.get("maintenance"), dict):
        raise ValueError("/metrics lacks adaptive backend maintenance metrics")
    return value


def counter(value: dict, group: str, key: str) -> int:
    return int(value.get(group, {}).get(key, 0))


def update_evidence(evidence: Evidence, initial: dict, snapshots: list[dict], log: str = "",
                    preexisting: set[str] | None = None):
    for sample in snapshots:
        value = sample["backend"]
        evidence.sampling_observed |= counter(value, "maintenance", "samples_offered") > counter(initial, "maintenance", "samples_offered")
        quality = value.get("expert_quality", {})
        previous_quality = initial.get("expert_quality", {})
        fresh = ("sequence" not in previous_quality or
                 int(quality.get("sequence", 0)) > int(previous_quality["sequence"]))
        outcome = quality.get("outcome", "") if fresh else ""
        evidence.local_acceptance_observed |= outcome in {"accepted_local", "candidate_queued", "restart_revalidated"}
        evidence.local_rejection_observed |= outcome in {"rejected_local", "restart_rejected"}
        evidence.candidate_queue_observed |= outcome == "candidate_queued"
        if "owner" in value:
            # A delayed initial owner snapshot is a baseline, never evidence
            # that historical compact publications happened during this run.
            if "owner" not in initial:
                initial["owner"] = dict(value["owner"])
            evidence.compact_publication_observed |= counter(value, "owner", "compact_published") > counter(initial, "owner", "compact_published")
        evidence.artifact_revalidation_observed |= outcome == "restart_revalidated"
    evidence.local_acceptance_observed |= bool(re.search(r"\[ds41-requantize\].* accepted=1\b", log))
    evidence.local_rejection_observed |= bool(re.search(r"\[ds41-requantize\].* accepted=0\b", log))
    reused = set(re.findall(r"\[ds41-requantize\] restart=([0-9a-f]{64}) calibration=", log))
    queued = set(re.findall(r"\[ds41-requantize\].* sidecar=([0-9a-f]{64}) queued=1\b", log))
    evidence.candidate_queue_observed |= bool(queued)
    evidence.local_acceptance_observed |= evidence.candidate_queue_observed
    evidence.artifact_revalidation_observed |= bool(reused & queued)
    matched = reused & queued & (preexisting or set())
    evidence.revalidated_preexisting_candidate_ids = sorted(
        set(evidence.revalidated_preexisting_candidate_ids or []) | matched)
    evidence.preexisting_artifact_revalidation_observed |= bool(matched)
    # Generic idle_evaluated includes cohort waiting; it is NOT numerical proof.
    evidence.evaluation_observed = evidence.local_acceptance_observed or evidence.local_rejection_observed


def qualification_complete(evidence: Evidence, require_artifact_revalidation: bool,
                           require_preexisting: bool = False) -> bool:
    return evidence.compact_publication_observed and (
        not require_artifact_revalidation or evidence.artifact_revalidation_observed) and (
        not require_preexisting or (evidence.preexisting_artifact_revalidation_observed
            and evidence.distinct_cold_process_observed
            and bool(evidence.published_preexisting_candidate_ids)))


def valid_artifacts(directory: Path | None) -> set[str]:
    """Bounded verification of actual sidecar manifest/payload hashes."""
    found: set[str] = set()
    if directory is None or not directory.exists():
        return found
    for ordinal, entry in enumerate(directory.iterdir()):
        if ordinal>=256:
            raise ValueError("sidecar inspection bounded at256 directory entries")
        if not re.fullmatch(r"[0-9a-f]{64}", entry.name) or not entry.is_dir() or entry.is_symlink():
            continue
        manifest = entry / "manifest.json"
        if manifest.is_symlink() or manifest.stat().st_size > 1 << 20:
            continue
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry.name:
            continue
        value = json.loads(raw)
        weights = value.get("weights", [])
        if len(weights) != 3 or sum(int(w["bytes"]) for w in weights) > 32 << 20:
            continue
        for i, weight in enumerate(weights):
            payload = entry / f"{i}.bin"
            if payload.is_symlink() or payload.stat().st_size != weight["bytes"]:
                break
            if hashlib.sha256(payload.read_bytes()).hexdigest() != weight["sha256"]:
                break
        else:
            found.add(entry.name)
    return found


def save(path: Path, result: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Cold restart: first run with --server-pid OLD_PID and save its JSON; "
        "stop that server, start a new one, then pass --server-pid NEW_PID "
        "--previous-run FIRST.json --require-preexisting-artifact-revalidation "
        "--sidecars STATE/experts --server-log NEW.log. The tool never restarts a server."))
    parser.add_argument("--url", default="http://127.0.0.1:8142")
    parser.add_argument("--requests", type=int, default=24, help="finite varied traffic cohort, at most32")
    parser.add_argument("--start-index", type=int, default=0,
                        help="first distinct prompt index when continuing a prior traffic cohort")
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--deadline", type=float, default=600,
                        help="total wall cap; explicitly exceeding600 extends only idle evaluation watch")
    parser.add_argument("--settle-seconds", type=float, default=2.2, help="idle dwell between cohort requests")
    parser.add_argument("--poll-seconds", type=float, default=2)
    parser.add_argument("--server-log", type=Path, help="optional existing log; only newly appended bytes are inspected")
    parser.add_argument("--sidecars", type=Path, help="optional existing state/experts directory for artifact hash checks")
    parser.add_argument("--require-artifact-revalidation", action="store_true",
                        help="require stored-candidate revalidation plus compact publication; does not prove a process restart")
    parser.add_argument("--require-preexisting-artifact-revalidation", action="store_true",
                        help="require revalidation of a candidate authenticated before traffic, plus same-ID resident publication on a verified distinct cold process")
    parser.add_argument("--server-pid", type=int,
                        help="native local listener PID; records boot/PID/startticks evidence")
    parser.add_argument("--previous-run", type=Path,
                        help="prior qualification JSON containing process identity and authenticated IDs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.require_preexisting_artifact_revalidation:
        if not args.sidecars or not args.server_log or not args.server_pid or not args.previous_run:
            parser.error("preexisting revalidation requires --sidecars, --server-log, --server-pid and --previous-run")
        args.require_artifact_revalidation = True
    if not 1 <= args.requests <= 32 or not 2 <= args.output_tokens <= 256 or args.deadline <= 0:
        parser.error("requests1..32, output-tokens2..256 and positive deadline required")
    if args.start_index < 0:
        parser.error("start-index must be nonnegative")
    if not 0 <= args.settle_seconds <= 60 or not 0 < args.poll_seconds <= 60:
        parser.error("settle-seconds0..60 and poll-seconds(0,60] required")
    url = args.url.rstrip("/")
    started = time.monotonic()
    end = started + args.deadline
    traffic_end = started + min(args.deadline, 600)
    evidence = Evidence(persisted_candidate_ids=[])
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "url": url,
              "deadline_s": args.deadline, "requested_cohort": args.requests,
              "prompt_start_index": args.start_index,
              "artifact_revalidation_required": args.require_artifact_revalidation,
              "preexisting_artifact_revalidation_required": args.require_preexisting_artifact_revalidation,
              "requests": [], "metrics": [], "idle_started_s": None,
              "scope": "actual HTTP sampled local expert approximation; no whole-model quality claim"}
    log_offset = args.server_log.stat().st_size if args.server_log else 0
    initial: dict = {}
    old_artifacts: set[str] = set()
    cold_artifacts: set[str] = set()
    process: dict | None = None
    initial_experts: dict[str, dict] = {}
    def remaining():
        return max(.001, end - time.monotonic())
    def observe():
        if process is not None and server_identity(args.server_pid, url) != process:
            raise ValueError("server process changed during qualification")
        value = metrics(url, min(30, remaining()))
        result["metrics"].append({"elapsed_s": time.monotonic() - started, "backend": value})
        log = ""
        if args.server_log:
            with args.server_log.open("rb") as source:
                source.seek(log_offset)
                log = source.read(8 << 20).decode("utf-8", errors="replace")
        update_evidence(evidence, initial, result["metrics"], log, old_artifacts)
        if args.require_preexisting_artifact_revalidation and evidence.compact_publication_observed:
            observations = []
            for layer, expert, candidate in publication_candidates(log, cold_artifacts):
                info = expert_info(url, layer, expert, min(30, remaining()))
                observations.append({"layer": layer, "expert": expert, "candidate_id": candidate,
                                     "info": info})
                baseline = initial_experts[candidate]
                if (info.get("current_id") == candidate and
                        int(info.get("version", 0)) > int(baseline["version"])):
                    evidence.published_preexisting_candidate_ids = sorted(set(
                        evidence.published_preexisting_candidate_ids or []) | {candidate})
            result["same_id_publication_observations"] = observations
        result["summary"] = asdict(evidence)
        save(args.output, result)
        return value
    def generate(index: int, role: str):
        request_started = time.monotonic()
        body = {"model": "ds41", "messages": [{"role": "user", "content": prompt(index)}],
                "temperature": 0, "max_tokens": args.output_tokens, "reasoning_effort": "none",
                "stream": True, "stream_options": {"include_usage": True}}
        with post(url + "/v1/chat/completions", body, min(60, remaining())) as response:
            measured = read_stream(response, request_started)
        result["requests"].append({"index": index, "role": role, "usage": measured["usage"],
                                   "wall_s": measured["wall_s"], "elapsed_s": time.monotonic()-started})
        return observe()
    try:
        if args.server_pid:
            process = server_identity(args.server_pid, url)
            result["server_process_identity"] = process
        initial = metrics(url, min(30, remaining()))
        result["initial_metrics"] = initial
        old_artifacts = valid_artifacts(args.sidecars)
        result["initial_candidate_ids"] = sorted(old_artifacts)
        if args.require_preexisting_artifact_revalidation and not old_artifacts:
            raise ValueError("no authenticated preexisting candidate is available")
        if args.require_preexisting_artifact_revalidation:
            if args.previous_run.stat().st_size > 16 << 20:
                raise ValueError("prior qualification JSON exceeds16MiB")
            prior = json.loads(args.previous_run.read_text())
            previous_identity = prior.get("server_process_identity", {})
            if identity_key(previous_identity) == identity_key(process):
                raise ValueError("cold qualification requires a distinct server process")
            prior_ids = set(prior.get("initial_candidate_ids", [])) | set(
                prior.get("summary", {}).get("persisted_candidate_ids", []))
            cold_artifacts = old_artifacts & prior_ids
            if not cold_artifacts:
                raise ValueError("no authenticated initial candidate also recorded by the prior process")
            result["previous_server_process_identity"] = previous_identity
            result["cold_authenticated_initial_candidate_ids"] = sorted(cold_artifacts)
            for candidate in sorted(cold_artifacts):
                manifest = json.loads((args.sidecars / candidate / "manifest.json").read_bytes())
                binding = manifest["provenance"]
                layer, expert = int(binding["layer"]), int(binding["expert"])
                if not 0 <= layer < 40 or not 0 <= expert < 384:
                    raise ValueError("authenticated candidate has invalid expert binding")
                initial_experts[candidate] = expert_info(url, layer, expert, min(30, remaining()))
                if int(initial_experts[candidate].get("version", -1)) < 0:
                    raise ValueError("initial expert state lacks a valid generation")
            result["initial_expert_states"] = initial_experts
            evidence.distinct_cold_process_observed = True
        try:
            with deadline(max(.001, traffic_end-time.monotonic())):
                for i in range(args.start_index, args.start_index + args.requests):
                    if time.monotonic() >= traffic_end:
                        break
                    generate(i, "cohort")
                    time.sleep(min(args.settle_seconds, remaining(), max(0, traffic_end-time.monotonic())))
        except TimeoutError:
            if time.monotonic()<traffic_end-.05:
                raise
            result["traffic_deadline_reached"] = True
        result["idle_started_s"] = time.monotonic() - started
        publication_probe_sent = False
        # Separate deadline scopes: the benchmark helper intentionally does not
        # preserve an enclosing timer, so they must never be nested.
        with deadline(remaining()):
            while time.monotonic() < end:
                observe()
                if evidence.candidate_queue_observed and not publication_probe_sent:
                    publication_probe_sent = True
                    generate(args.start_index + args.requests, "owner_publication_probe")
                if qualification_complete(evidence, args.require_artifact_revalidation,
                                          args.require_preexisting_artifact_revalidation):
                    result["stopped_reason"] = ("compact_publication_and_preexisting_artifact_revalidation_observed"
                        if args.require_preexisting_artifact_revalidation else
                        "compact_publication_and_artifact_revalidation_observed"
                        if args.require_artifact_revalidation else "compact_publication_observed")
                    break
                time.sleep(min(args.poll_seconds, remaining()))
            else:
                result["stopped_reason"] = "deadline_reached"
    except TimeoutError as exc:
        if time.monotonic()>=end-.05:
            result["stopped_reason"] = "deadline_reached"
        else:
            result.update(error=str(exc),stopped_reason="request_timeout")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        result.update(error=str(exc), stopped_reason="request_or_observation_error")
    # Inspection stays bounded by the store's existing quota; explicit file
    # errors are recorded without changing any inference/evaluation decision.
    try:
        evidence.persisted_candidate_ids = sorted(valid_artifacts(args.sidecars) - old_artifacts)
    except (OSError, ValueError, KeyError) as exc:
        result["artifact_inspection_error"] = str(exc)
    if args.require_artifact_revalidation:
        result["qualification_status"] = (
            "complete" if qualification_complete(evidence, True,
                args.require_preexisting_artifact_revalidation) and not result.get("error")
            else "inconclusive")
    result["elapsed_s"] = time.monotonic() - started
    result["summary"] = asdict(evidence)
    save(args.output, result)
    print(json.dumps({"summary": result["summary"], "stopped_reason": result.get("stopped_reason"),
                      "requests_completed": len(result["requests"]), "error": result.get("error"),
                      **({"qualification_status": result["qualification_status"]}
                         if args.require_artifact_revalidation else {})}, indent=2))
    return 1 if (result.get("error") or (args.require_artifact_revalidation and
                 not qualification_complete(evidence, True,
                     args.require_preexisting_artifact_revalidation))) else 0


if __name__ == "__main__":
    raise SystemExit(main())
