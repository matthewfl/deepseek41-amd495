#!/usr/bin/env python3
"""Pure-data qualification of the fixed UMC calibration job; no hardware access."""
import argparse
import json
import math
from pathlib import Path

BYTES_PER_CAS = 64
MODES = {"all", "read", "write"}
MIN_ACTIVE_SECONDS = 0.3
MAX_AGGREGATE_MASK_ERROR = 0.02
MIN_KNOWN_BYTE_RATIO = 0.90
MAX_KNOWN_BYTE_RATIO = 1.15
MAX_BACKGROUND_FRACTION = 0.05
MAX_CACHE_READ_FRACTION = 0.25


def _number(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name}: invalid value {value}")
    return value


def _phase(raw):
    ready, done = raw["READY"], raw["DONE"]
    name = raw["phase"]
    if ready["phase"] != name or done["phase"] != name:
        raise ValueError("Phase identity mismatch")
    kind = ready["traffic_kind"]
    if kind not in {"idle", "read", "write", "cache_read"}:
        raise ValueError(f"Unknown calibration traffic kind: {kind}")
    if done["traffic_kind"] != kind:
        raise ValueError("Traffic kind changed during phase")
    footprint = _number(ready["buffer_bytes"], "buffer_bytes")
    if done["buffer_bytes"] != footprint:
        raise ValueError("Footprint changed during phase")
    seconds = _number(done["gpu_ms"], "gpu_ms") / 1000
    if kind == "idle":
        seconds = _number(done["child_wall_ns"], "idle child_wall_ns", 1) / 1e9
    if seconds < MIN_ACTIVE_SECONDS:
        raise ValueError(f"{name}: measurement shorter than {MIN_ACTIVE_SECONDS}s")
    lower = _number(raw["window_common_lower_ns"], "window lower", 1) / 1e9
    upper = _number(raw["window_outer_upper_ns"], "window upper", 1) / 1e9
    if not lower <= upper or upper - lower > max(0.002, 0.01 * lower):
        raise ValueError(f"{name}: excessive or inverted counter snapshot skew")
    if seconds > upper * 1.02:
        raise ValueError(f"{name}: GPU time exceeds counter window")
    cells = {}
    for entry in raw["delta"]:
        key = (entry["umc"], entry["mode"])
        if key in cells or key[0] not in range(16) or key[1] not in MODES:
            raise ValueError("Invalid or duplicate UMC/mode")
        value = entry["value"]
        if type(value) is not int or value < 0:
            raise ValueError("Counter delta must be a nonnegative integer")
        cells[key] = value
    if set(cells) != {(u, m) for u in range(16) for m in MODES}:
        raise ValueError("Missing counter: require all 16 UMCs and three masks")
    totals = {m: sum(cells[u, m] for u in range(16)) for m in MODES}
    mask_error = abs(totals["all"] - totals["read"] - totals["write"]) / max(1, totals["all"])
    logical = {m: _number(done[f"logical_{m}_bytes"], f"logical_{m}_bytes")
               for m in ("read", "write")}
    return {
        "phase": name, "kind": kind, "buffer_bytes": footprint,
        "gpu_seconds": seconds, "window_lower_seconds": lower,
        "window_upper_seconds": upper, "counts": totals,
        "CAS_byte_hypothesis": {m: totals[m] * BYTES_PER_CAS for m in MODES},
        "logical_bytes": logical, "mask_closure_relative_error": mask_error,
        "active_UMCs": {m: sum(cells[u, m] > 0 for u in range(16)) for m in MODES},
    }


def check_calibration(job_receipt):
    """Return qualification plus diagnostics; malformed or incomplete data fails closed.

    The runner independently checks child pins, credentials, PASS, exit and
    counter restoration. This function checks traffic evidence only.
    """
    report = {"schema": 1, "pass": False, "bytes_per_CAS_hypothesis": BYTES_PER_CAS,
              "failures": [], "phases": [], "limits": [
                  "Includes host/background traffic; event time is not the counter window.",
                  "No cold-layer traffic extrapolation from repeated warm kernel fixtures."]}
    failures = report["failures"]
    try:
        phases = [_phase(p) for p in job_receipt["phases"]]
        if len({p["phase"] for p in phases}) != len(phases):
            raise ValueError("Repeated phase identity")
        report["phases"] = phases
        idle = [p for p in phases if p["kind"] == "idle"]
        if len(idle) < 2:
            raise ValueError("Need bracketing idle controls")
        if phases[0]["kind"] != "idle" or phases[-1]["kind"] != "idle":
            raise ValueError("Idle controls must bracket calibration")
        background = {m: max(p["CAS_byte_hypothesis"][m] / p["window_lower_seconds"]
                             for p in idle) for m in MODES}
        report["maximum_idle_CAS_bytes_per_second"] = background
        for p in phases:
            # Quiet idle phases may have skew comparable to their small counts;
            # only active controls qualify mask additivity.
            if p["kind"] != "idle" and p["mask_closure_relative_error"] > MAX_AGGREGATE_MASK_ERROR:
                failures.append(f'{p["phase"]}: all != read + write within 2%')
        for kind, mode in (("read", "read"), ("write", "write")):
            cases = [p for p in phases if p["kind"] == kind]
            if len({p["buffer_bytes"] for p in cases}) < 2:
                failures.append(f"{kind}: need at least two distinct large footprints")
                continue
            logical_values = [p["logical_bytes"][mode] for p in cases]
            if min(logical_values) <= 0 or max(logical_values) < 1.8 * min(logical_values):
                failures.append(f"{kind}: insufficient known-byte range for linearity")
            ratios = []
            for p in cases:
                if p["buffer_bytes"] < 512 * 1024**2:
                    failures.append(f'{p["phase"]}: large control footprint is below 512 MiB')
                logical = p["logical_bytes"][mode]
                observed = p["CAS_byte_hypothesis"][mode]
                noise_bound = background[mode] * p["window_upper_seconds"]
                lower_ratio = max(0, observed - noise_bound) / max(1, logical)
                upper_ratio = observed / max(1, logical)
                p["known_byte_ratio_interval"] = [lower_ratio, upper_ratio]
                p["idle_background_bound_bytes"] = noise_bound
                if noise_bound > MAX_BACKGROUND_FRACTION * max(1, logical):
                    failures.append(f'{p["phase"]}: idle background exceeds 5% of known bytes')
                if lower_ratio < MIN_KNOWN_BYTE_RATIO or upper_ratio > MAX_KNOWN_BYTE_RATIO:
                    failures.append(f'{p["phase"]}: 64B/CAS does not reproduce known bytes within 0.90..1.15')
                if p["active_UMCs"][mode] != 16:
                    failures.append(f'{p["phase"]}: not all 16 UMCs active for {mode}')
                ratios.append((lower_ratio + upper_ratio) / 2)
            if ratios and max(ratios) - min(ratios) > 0.10:
                failures.append(f"{kind}: normalized byte totals vary by more than 0.10 across sizes")
        cache = [p for p in phases if p["kind"] == "cache_read"]
        if not cache:
            failures.append("Missing cache-reuse control")
        for p in cache:
            logical = p["logical_bytes"]["read"]
            ratio = p["CAS_byte_hypothesis"]["read"] / max(1, logical)
            p["cache_read_CAS_bytes_per_logical_byte"] = ratio
            if not 0 < p["buffer_bytes"] <= 8 * 1024**2 or logical <= 0:
                failures.append(f'{p["phase"]}: invalid small cache control')
            if ratio > MAX_CACHE_READ_FRACTION:
                failures.append(f'{p["phase"]}: no strong cache/DRAM traffic contrast (ratio >0.25)')
        report["pass"] = not failures
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        failures.append(f"Malformed/incomplete calibration: {exc}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check_calibration(json.loads(args.receipt.read_text()))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
