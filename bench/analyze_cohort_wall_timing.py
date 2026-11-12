#!/usr/bin/env python3
"""Partition completed cohort CPU-wall reports; never infer GPU utilization."""
import argparse
import json
from pathlib import Path
import re


def analyze(log, http_wall_s):
    reports = [dict(re.findall(r"(\w+)=([^ ]+)", line)) for line in log.splitlines()
               if line.startswith("[ds41-cohort-wall]")]
    assert reports and all(r["accounting_valid"] == "1" for r in reports)
    complete = [r for r in reports if r["status"] == "complete"]
    assert len(complete) == 1, "Require one complete cohort; retain partial records separately"
    r = complete[0]
    assert r["clock"] == "steady_cpu_wall" and r["gpu_busy"] == "unmeasured"
    phases = ["prepare", "build", "allocate", "compute", "finish", "retire", "advance", "control"]
    ms = lambda key: float(r[key + "_ms"])
    assert abs(sum(ms(k) for k in phases) - ms("step")) <= .01
    assert abs(sum(ms(k) for k in ["begin", "step", "cleanup", "scheduler_or_other_gap"])
               - ms("wall")) <= .01
    outside_s = http_wall_s - ms("wall") / 1000
    assert outside_s >= -.00001, "Cohort residency exceeds HTTP wall; inspect clock/scope"
    labels = [("begin", "Cohort begin/setup"), ("prepare", "Member prepare"),
              ("build", "Packed graph build"), ("allocate", "Packed graph allocation"),
              ("compute", "Packed FFN graph compute"), ("finish", "Member finish"),
              ("retire", "Packed graph retirement"), ("advance", "Member advance"),
              ("control", "Other cohort step control"), ("cleanup", "Cohort cleanup"),
              ("scheduler_or_other_gap", "Between-call scheduler/other gap")]
    values = [(label, ms(key) / 1000) for key, label in labels]
    values.append(("HTTP time outside cohort residency", max(0, outside_s)))
    target_wall = 524.288
    required_saving = max(0, http_wall_s - target_wall)
    rows = []
    for label, seconds in values:
        remaining_budget = target_wall - (http_wall_s - seconds)
        rows.append({
            "phase": label, "seconds": seconds,
            "http_wall_fraction": seconds / http_wall_s,
            "proportional_1000tps_seconds": seconds * target_wall / http_wall_s,
            # Amdahl bounds hold other phases fixed; overlap/contention can change them.
            "maximum_saving_if_eliminated_seconds": seconds,
            "fraction_of_required_saving_if_eliminated": (
                seconds / required_saving if required_saving else None),
            "can_reach_target_by_this_phase_alone": remaining_budget > 0,
            "required_phase_speedup_if_others_unchanged": (
                max(1.0, seconds / remaining_budget) if remaining_budget > 0 else None),
        })
    assert abs(sum(row["seconds"] for row in rows) - http_wall_s) <= .00002
    return {
        "scope": "CPU-wall spans at existing synchronous boundaries; no GPU busy measurement",
        "http_wall_s": http_wall_s, "target_wall_s": target_wall,
        "required_wall_saving_seconds": required_saving,
        "proportional_allocation_is_forecast": False,
        "rows": rows, "complete_report": r,
        "other_reports": [q for q in reports if q is not r],
        "limitations": [
            "Prepare/compute/finish include existing API and synchronization work, not isolated GPU kernels.",
            "Do not add step_ms or wall_ms to their constituent phases again.",
            "Engram not-ready yields are counts, not I/O-wait durations.",
            "A proportional target allocation is accounting, not a demonstrated feasible speedup.",
            "Single-phase speedup bounds hold all other durations fixed; they do not predict overlap or contention.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--http-wall-seconds", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assert a.http_wall_seconds > 0
    result = analyze(a.log.read_text(errors="replace"), a.http_wall_seconds)
    result["source_log"] = str(a.log)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(a.output)


if __name__ == "__main__":
    main()
