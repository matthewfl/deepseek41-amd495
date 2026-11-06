#!/usr/bin/env python3
"""Compare completed same-binary traced/untraced requests, without stage inference."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def telemetry(run, start, end, pid):
    samples = []
    for line in (run / "process-gpu-samples.jsonl").open():
        sample = json.loads(line)
        if start <= sample["monotonic_ns"] / 1e9 <= end:
            samples.append(sample)
    result = {"samples": len(samples), "scope": "Sparse observations, not active-cycle integrals"}
    for suffix, name, divisor in [
        ("/freq1_input", "clock_GHz", 1e9),
        ("/power1_average", "reported_power_W", 1e6),
        ("/gpu_busy_percent", "reported_gpu_busy_percent", 1),
    ]:
        values = [float(v.strip()) / divisor for s in samples
                  for k, v in s["files"].items() if k.endswith(suffix) and v.strip().isdigit()]
        result[name] = ({"count": len(values), "min": min(values),
                         "median": statistics.median(values), "mean": statistics.mean(values),
                         "max": max(values)} if values else None)
    process_samples = [(s, s["processes"][str(pid)]) for s in samples
                       if str(pid) in s["processes"]]
    swap = []
    for _, process in process_samples:
        match = re.search(r"^VmSwap:\s+(\d+) kB", process["status"], re.M)
        if match:
            swap.append(int(match[1]) * 1024)
    result["sampled_peak_process_swap_bytes"] = max(swap) if swap else None
    if len(process_samples) >= 2:
        def cpu_ticks(process):
            fields = process["stat"].split(") ", 1)[1].split()
            return int(fields[11]) + int(fields[12])
        first, last = process_samples[0], process_samples[-1]
        elapsed = (last[0]["monotonic_ns"] - first[0]["monotonic_ns"]) / 1e9
        seconds = (cpu_ticks(last[1]) - cpu_ticks(first[1])) / os.sysconf("SC_CLK_TCK")
        result["process_cpu"] = {"sample_interval_wall_s": elapsed, "cpu_seconds": seconds,
                                 "average_core_equivalents": seconds / elapsed}
    return result


def summarize(run):
    for name in ["launcher-result.json", "control-result.json"]:
        assert read(run / name)["returncode"] == 0, (run, name)
    summary = read(run / "control128k/summary.json")
    assert summary["accepted"] and summary["all_prompts_fresh"]
    assert summary["context_tokens"] == 131072 and summary["streams"] == 4
    assert summary["prefill_fresh_tokens"] == 524288 and summary["prefill_cached_tokens"] == 0
    assert summary["prefill_only"] and summary["output_tokens"] == 1
    log = (run / "server.log").read_text(errors="replace")
    assert "[ds41-prefill-cohort] formed=1 members=4" in log
    assert "selected_rows=2048 " in log
    assert not any(x in log for x in ["fallback=preflight_ordinary512", "fallback=ordinary512",
                                     "[ds41-prefill-cohort] formed=0"])
    streams = [read(run / f"control128k/stream-{i}.json") for i in range(4)]
    assert all(s["actual_prompt_tokens"] == 131072 and s["cached_prefix_tokens"] == 0
               and s["cold_prefill_sample_complete"] for s in streams)
    start = min(s["request_started_monotonic"] for s in streams)
    end = max(s["request_started_monotonic"] + s["time_to_first_token_s"] for s in streams)
    assert abs(end - start - summary["prefill_shared_wall_s"]) < .01
    snapshot = read(run / "snapshot-receipt.json")
    for name, expected in snapshot["files"].items():
        assert hashlib.sha256((run / "runtime" / name).read_bytes()).hexdigest() == expected, name
    initial = read(run / "initial-metrics.json")
    final = read(run / "final-metrics.json")
    observations = [metrics["backend"].get("owner", {}).get("route_observations")
                    for metrics in [initial, final]]
    delta = None
    if all(observations):
        delta = {key: observations[1][key] - observations[0][key] for key in ["native", "total"]}
        delta["native_fraction"] = delta["native"] / delta["total"] if delta["total"] else None
    pid = read(run / "control-result.json")["native_pid"]
    return {
        "artifact": str(run), "runtime_commit": snapshot["runtime_production_commit"],
        "runtime_hashes": snapshot["files"], "fresh_tokens": summary["prefill_fresh_tokens"],
        "wall_s": summary["prefill_shared_wall_s"],
        "aggregate_fresh_tps": summary["aggregate_fresh_prefill_tokens_per_s"],
        "request_message_hashes": [digest(s["request_messages"]) for s in streams],
        "telemetry": telemetry(run, start, end, pid),
        "journal_observation_delta": delta,
        "journal_delta_unavailable_reason": (
            "Missing initial or final owner observation; no zero baseline assumed" if delta is None else None),
        "baseline_experts": final["backend"]["baseline"],
        "final_optional_expert_bytes": final["backend"]["owner"]["optional_physical_bytes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--untraced", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    old, new = summarize(args.reference), summarize(args.untraced)
    assert old["runtime_commit"] == new["runtime_commit"]
    assert old["runtime_hashes"] == new["runtime_hashes"]
    assert old["request_message_hashes"] == new["request_message_hashes"]
    assert (args.reference / "server.toml").read_bytes() == (args.untraced / "server.toml").read_bytes()
    result = {
        "scope": "Completed same-frozen-binary traced/untraced four-stream fresh128K comparison",
        "reference": old, "untraced": new,
        "throughput_ratio": new["aggregate_fresh_tps"] / old["aggregate_fresh_tps"],
        "saved_wall_s": old["wall_s"] - new["wall_s"],
        "target_tps": 1000,
        "target_reached_in_this_single_run": new["aggregate_fresh_tps"] >= 1000,
        "limitations": [
            "Noninterleaved single runs; adaptive routes, cache state and clocks may differ.",
            "No new per-stage trace exists; old stage times cannot be rescaled as measurements.",
            "Sparse power/clock observations cannot establish a causal power mechanism.",
            "A changed measurement configuration is not a new kernel optimization.",
        ],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["throughput_ratio", "saved_wall_s",
                                            "target_reached_in_this_single_run"]}))


if __name__ == "__main__":
    main()
