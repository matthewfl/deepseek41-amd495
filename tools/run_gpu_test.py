#!/usr/bin/env python3
"""Run an explicitly selected synthetic GPU test under an exclusive lock."""
import os
from pathlib import Path
import subprocess
import sys

from amd495_defaults import EXECUTOR_DEFAULTS
from gpu_lock import exclusive_gpu


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: run_gpu_test.py /path/to/test-binary")
    root = Path(__file__).resolve().parents[1]
    try:
        with exclusive_gpu():
            return run(Path(sys.argv[1]), root)
    except BlockingIOError as exc:
        print(f"GPU test skipped: {exc}", file=sys.stderr)
        return 77


def run(binary, root):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("LUCE_", "GGML_"))}
    env.update(EXECUTOR_DEFAULTS)
    # Explicit synthetic-test selector survives the GGML/LUCE sanitization.
    arena = env.get("DS41_ARENA_VALIDATION")
    if arena is not None:
        if arena not in ("0", "1"):
            raise ValueError("DS41_ARENA_VALIDATION must be 0 or 1")
        env["GGML_CUDA_EAGER_POOL_ARENA"] = arena
    # Fixtures control their own synthetic data. Never load a model/server.
    return subprocess.run([str(binary)], env=env, cwd=root).returncode


if __name__ == "__main__":
    raise SystemExit(main())
