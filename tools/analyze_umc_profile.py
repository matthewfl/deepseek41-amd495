#!/usr/bin/env python3
"""Report calibrated system UMC traffic during fixed kernel replay windows."""
import argparse
import json
import math
from pathlib import Path
from umc_calibration_gate import check_calibration


def analyze(receipt):
    if receipt.get("status") != "completed":
        raise ValueError("Profile is not complete; inspect its failure receipt instead")
    restoration = receipt.get("restoration", {})
    if restoration.get("verified") is not True or restoration.get("errors"):
        raise ValueError("Counter restoration is not verified")
    if receipt.get("journal_errors") or receipt.get("cleanup_errors"):
        raise ValueError("Profile journal/cleanup errors")
    jobs = receipt["jobs"]
    if not jobs or jobs[0]["name"] != "calibration":
        raise ValueError("First job must be the known-traffic calibration")
    if any(j.get("exitcode") != 0 or j.get("PASS", {}).get("type") != "PASS" for j in jobs):
        raise ValueError("A child did not finish its numerical checks and exit normally")
    calibration = check_calibration(jobs[0])
    if not calibration["pass"] or receipt.get("calibration_gate", {}).get("pass") is not True:
        raise ValueError("Known-traffic calibration did not qualify 64B/CAS")
    rows = []
    for job in jobs[1:]:
        for phase in job["phases"]:
            done = phase["DONE"]
            repeats = done["repeats"]
            if type(repeats) is not int or repeats <= 0:
                raise ValueError("Expected positive replay count")
            seconds = done["gpu_ms"] / 1000
            lower = phase["window_common_lower_ns"] / 1e9
            upper = phase["window_outer_upper_ns"] / 1e9
            if not all(math.isfinite(x) and x > 0 for x in (seconds, lower, upper)) or lower > upper:
                raise ValueError("Invalid event time or counter snapshot bounds")
            if seconds > upper * 1.02:
                raise ValueError("Event duration exceeds its counter window")
            cells = {}
            for cell in phase["delta"]:
                key = (cell["umc"], cell["mode"])
                if key in cells or type(cell["value"]) is not int or cell["value"] < 0:
                    raise ValueError("Duplicate/invalid counter delta")
                cells[key] = cell["value"]
            if set(cells) != {(u, m) for u in range(16) for m in ("all", "read", "write")}:
                raise ValueError("Incomplete counter geometry")
            totals = {m: 64 * sum(cells[u, m] for u in range(16)) for m in ("all", "read", "write")}
            closure = abs(totals["all"] - totals["read"] - totals["write"]) / max(1, totals["all"])
            if closure > .02:
                raise ValueError("Stage direction-mask closure exceeds 2%; do not publish its traffic rates")
            flops = done.get("useful_flops_per_call", done.get("useful_dot_flops_per_repeat"))
            if flops is not None and (isinstance(flops, bool) or not isinstance(flops, (int, float)) or not math.isfinite(flops) or flops < 0):
                raise ValueError("Invalid useful FLOP count")
            row = {
                "job": job["name"], "phase": phase["phase"], "repeats": repeats,
                "event_seconds": seconds, "event_ms_per_call": seconds * 1000 / repeats,
                "counter_window_seconds": [lower, upper],
                "observed_system_UMC_bytes": totals,
                "GB_per_call": {m: b / repeats / 1e9 for m, b in totals.items()},
                "GB_per_event_second": {m: b / seconds / 1e9 for m, b in totals.items()},
                "GB_per_counter_second_range": {m: [b / upper / 1e9, b / lower / 1e9]
                                                for m, b in totals.items()},
                "mask_closure_relative_error": closure,
                "useful_flops_per_call": flops,
                "useful_TF_per_event_second": None if flops is None else flops * repeats / seconds / 1e12,
                "scope": done.get("fixture_scope", done.get("scope")),
                "backing": done.get("backing"),
            }
            rows.append(row)
    return {"schema": 1, "calibration": calibration, "rows": rows, "limits": [
        "System-wide UMC traffic during GPU replay, including host/background traffic.",
        "Repeated fixed warm fixtures are not full-server cold-layer traffic.",
        "Event duration and counter-window duration are distinct; rates are labeled accordingly.",
        "No sum of component GB/s and no extrapolated engine TPS."]}


def markdown(result):
    lines = ["# Calibrated UMC traffic during fixed GPU fixtures", "",
             "All byte quantities use decimal GB. Counters are system-wide; these are",
             "warm replay controls, not a full-server traffic census or a new TPS result.", "",
             "|Job / phase|ms/call|Read GB/call|Write GB/call|Read+write GB/s (event)|Useful TF/s (event)|",
             "|---|---:|---:|---:|---:|---:|"]
    for row in result["rows"]:
        traffic = row["GB_per_call"]
        rate = row["GB_per_event_second"]
        tf = row["useful_TF_per_event_second"]
        tf_text = "unassigned" if tf is None else f"{tf:.3f}"
        lines.append(f'|{row["job"]} / {row["phase"]}|{row["event_ms_per_call"]:.3f}|'
                     f'{traffic["read"]:.5f}|{traffic["write"]:.5f}|'
                     f'{rate["read"] + rate["write"]:.2f}|{tf_text}|')
    lines += ["", "The JSON retains raw total bytes, counter-window bounds and bandwidth ranges.",
              "No throughput rates are added across stages. Native and pinned mapped arms",
              "must be compared with their recorded owner/backing and numerical scope.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.receipt.read_text()))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    with args.output.with_suffix(".md").open("x") as stream:
        stream.write(markdown(result))


if __name__ == "__main__":
    main()
