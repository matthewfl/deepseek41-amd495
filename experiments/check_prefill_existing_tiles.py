"""Bounded existing MMQ N8192 projection comparison; no model load."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

root = Path(__file__).resolve().parents[1]
out = root / "records/prefill-existing-8192-tiles.json"
if out.exists():
    raise FileExistsError(out)
base = Path(
    "/home/llm-server/ds41-lucebox-decode/adaptive/build-mixed/deps/llama.cpp/ggml/src"
)
rows = []
for typ, k, m, groups in (("iq2", 5120, 2304, 1), ("q2", 2304, 5120, 6)):
    for tile in (64, 128):
        label = f"{typ}-{tile}"
        env = dict(
            os.environ,
            GGML_CUDA_MMQ_MOE_X=str(tile),
            DS41_PROBE_DISTINCT_EXPERTS="1",
            LUCE_MMID_TELEMETRY="1",
            OMP_NUM_THREADS="32",
            LD_LIBRARY_PATH=str(base)
            + ":"
            + str(base / "ggml-hip")
            + ":"
            + os.environ.get("LD_LIBRARY_PATH", ""),
        )
        for key in (
            "GGML_CUDA_MMQ_X",
            "DS41_PROBE_MMB",
            "GGML_CUDA_MMQ_MOE_PERSISTENT",
        ):
            env.pop(key, None)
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
            "/home/llm-server/llm-lab/builds/ds41-quant-moe-8k",
            typ,
            str(k),
            str(m),
            "8192",
            "384",
            str(groups),
        ]
        with open("/home/llm-server/llm-lab/run/suite.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            started = time.monotonic()
            result = subprocess.run(
                command, env=env, text=True, capture_output=True, timeout=120
            )
        (root / f"records/prefill-existing-8192-{label}.log").write_text(
            result.stdout + "\nSTDERR\n" + result.stderr
        )
        record = dict(
            type=typ,
            tile=tile,
            returncode=result.returncode,
            wall_seconds=time.monotonic() - started,
        )
        for line in result.stdout.splitlines():
            if line.startswith("{"):
                record.update(json.loads(line))
        rows.append(record)
        out.write_text(
            json.dumps(
                dict(
                    scope="Synthetic projection, distinct row-rotated experts, existing MMQ kernels and current build-mixed libraries; not model TPS",
                    library_root=str(base),
                    cases=rows,
                ),
                indent=2,
            )
            + "\n"
        )
        print(json.dumps(record), flush=True)
        if result.returncode or not record.get("pass"):
            raise RuntimeError(label + " failed")
