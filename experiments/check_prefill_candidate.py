"""Existing-kernel scoped dispatch and exact IQ2 unpack qualification."""

import fcntl
import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
base = Path(
    "/home/llm-server/ds41-lucebox-decode/adaptive/build-mixed/deps/llama.cpp/ggml/src"
)
variants = Path(
    os.environ.get(
        "DS41_PREFILL_BUILD_DIR",
        "/home/llm-server/ds41-lucebox-iq2-loader/adaptive/build-prefill",
    )
)
output = root / "records/prefill-scoped-candidate.json"
if output.exists():
    raise FileExistsError(output)
records = []
for label, typ, k, m, groups, variant, mmb, registered in (
    ("iq2-base", "iq2", 5120, 2304, 1, "mmb-guard", False, False),
    ("iq2-perm", "iq2", 5120, 2304, 1, "perm-mmb-guard", False, False),
    ("q2-base", "q2", 2304, 5120, 6, "mmb-guard", False, False),
    ("q2-scoped-mmb", "q2", 2304, 5120, 6, "mmb-guard", True, False),
    ("q2-registered-fallback", "q2", 2304, 5120, 6, "mmb-guard", True, True),
):
    env = dict(
        os.environ,
        GGML_CUDA_MMQ_MOE_X="64",
        DS41_PROBE_DISTINCT_EXPERTS="1",
        LUCE_MMID_TELEMETRY="1",
        OMP_NUM_THREADS="32",
        GGML_CUDA_MMB_DS41_Q2K_DOWN=str(int(mmb)),
        LD_LIBRARY_PATH=str(variants / variant)
        + ":"
        + str(base)
        + ":"
        + str(base / "ggml-hip")
        + ":"
        + os.environ.get("LD_LIBRARY_PATH", ""),
    )
    for key in (
        "GGML_CUDA_MMQ_X",
        "DS41_PROBE_MMB",
        "DS41_PROBE_REGISTER_POINTERS",
        "GGML_CUDA_MMQ_MOE_PERSISTENT",
    ):
        env.pop(key, None)
    if registered:
        env["DS41_PROBE_REGISTER_POINTERS"] = "1"
    command = [
        "gdb",
        "--batch",
        "--return-child-result",
        "-iex",
        "set debuginfod enabled off",
        "-ex",
        "set pagination off",
        "-ex",
        "set confirm off",
        "-ex",
        "set disable-randomization off",
        "-ex",
        "set print thread-events off",
        "-ex",
        "run",
        "-ex",
        "thread apply all bt 24",
        "--args",
        str(root / "build/check-existing-prefill-projection-v2"),
        typ,
        str(k),
        str(m),
        "8192",
        "384",
        str(groups),
    ]
    with open("/home/llm-server/llm-lab/run/suite.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = subprocess.run(
            command, env=env, text=True, capture_output=True, timeout=120
        )
    (root / f"records/prefill-candidate-{label}.log").write_text(
        result.stdout + "\nSTDERR\n" + result.stderr
    )
    record = dict(
        label=label,
        returncode=result.returncode,
        variant=variant,
        mmb=mmb,
        registered=registered,
    )
    for line in result.stdout.splitlines():
        if line.startswith("{"):
            record.update(json.loads(line))
    records.append(record)
    output.write_text(
        json.dumps(
            dict(
                scope="Synthetic existing MMQ/MMB candidate; no model TPS",
                cases=records,
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(record), flush=True)
    if result.returncode or not record.get("pass"):
        raise RuntimeError(label + " failed")
    expected = "mmb" if mmb and not registered else "mmq"
    if "path=" + expected not in result.stderr:
        raise RuntimeError("dispatch not qualified")
assert records[0]["output_fnv64"] == records[1]["output_fnv64"]
assert records[2]["output_fnv64"] == records[4]["output_fnv64"]
