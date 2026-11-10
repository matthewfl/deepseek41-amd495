#!/usr/bin/env python3
"""Freeze already-qualified GPU children into one reviewed root counter plan."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run_umc_profile import validate_plan, verify_pins


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(children_path, dense_path):
    children = json.loads(children_path.read_text())
    dense = json.loads(dense_path.read_text())
    if [j["name"] for j in children] != ["memory", "ffn"]:
        raise ValueError("Require the qualified calibration and paired-FFN jobs")
    if {j["name"] for j in dense} != {
            "query_b_native", "query_b_mapped", "output_b_native", "output_b_mapped"}:
        raise ValueError("Require all four qualified dense children")
    children[0]["name"] = "calibration"
    jobs = children + dense
    for job in jobs:
        verify_pins(job["pins"])
        if job["name"] in {"calibration", "ffn"}:
            job["required_pass"] = {"numerical_pass": True, "guards_pass": True}
            if job["name"] == "ffn":
                job["required_pass"]["immutable_pass"] = True
        else:
            job["required_pass"] = {
                "inputs_immutable": True, "physical_bank_refunded": True,
                "FP64_spots": 64, "pool_guard_bytes": 4096,
                "full_output_words": 67108864 if job["name"].startswith("query_b") else 10485760,
            }
        wanted = [pathlib.Path("/opt/rocm/lib/libamdhip64.so.7"),
                  pathlib.Path("/opt/rocm/lib/libhsa-runtime64.so.1")]
        if job["name"] != "calibration":
            wanted += [pathlib.Path(p) for p in job["pins"]
                       if pathlib.Path(p).name.startswith("libggml") and ".so" in pathlib.Path(p).name]
            wanted += [pathlib.Path("/opt/rocm/lib/librocblas.so.5"),
                       pathlib.Path("/opt/rocm/lib/libhipblas.so.3")]
        required = {}
        for path in wanted:
            real = path.resolve(strict=True)
            required[str(real)] = digest(real)
            job["pins"][str(real)] = required[str(real)]
        job["required_maps"] = required
    sources = [ROOT / "tools" / name for name in (
        "run_umc_profile.py", "probe_umc_response.py", "probe_umc_msr_readonly.py",
        "umc_calibration_gate.py", "analyze_umc_profile.py")]
    sources += [pathlib.Path(__file__).resolve(), children_path, dense_path]
    plan = {
        "schema": 1, "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "total_timeout_s": 600,
        "gate_source": str(ROOT / "tools/umc_calibration_gate.py"),
        "pins": {str(path.resolve()): digest(path) for path in sources},
        "jobs": jobs,
        "scope": "Calibrate fixed UMC CAS masks, then profile warm fixed current-kernel fixtures. "
                 "GPU children run as UID1001. No new engine TPS result or cold-layer traffic claim.",
    }
    validate_plan(plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--children-jobs", type=pathlib.Path, required=True)
    parser.add_argument("--dense-jobs", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.children_jobs.resolve(), args.dense_jobs.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
    print(f"Prepared {len(plan['jobs'])} jobs; no GPU/MSR access: {args.output}")


if __name__ == "__main__":
    main()
