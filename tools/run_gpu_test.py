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
    maps = env.get("DS41_SHARED_MAP_VALIDATION")
    if maps is not None:
        if maps not in ("0", "1"):
            raise ValueError("DS41_SHARED_MAP_VALIDATION must be 0 or 1")
        env["LUCE_DS41_SHARE_PAGED_MAP_INPUTS"] = maps
    map_timing = env.get("DS41_SHARED_MAP_TIMING")
    if map_timing is not None:
        if map_timing not in ("0", "1"):
            raise ValueError("DS41_SHARED_MAP_TIMING must be 0 or 1")
        env["LUCE_DS41_PAGED_MAP_TIMING"] = map_timing
    seed = env.get("DS41_ENGRAM_SEED_VALIDATION")
    if seed is not None:
        if seed not in ("0", "1"):
            raise ValueError("DS41_ENGRAM_SEED_VALIDATION must be 0 or 1")
        env["LUCE_DS41_ENGRAM_SEED_READ_AHEAD"] = seed
    replacement = env.get("DS41_NATIVE_REPLACEMENT_VALIDATION")
    if replacement is not None:
        if replacement not in ("0", "1"):
            raise ValueError("DS41_NATIVE_REPLACEMENT_VALIDATION must be 0 or 1")
        env["LUCE_DS41_RESERVE_NATIVE_REPLACEMENT"] = replacement
    frequency = env.get("DS41_NORMALIZE_ROUTE_FREQUENCY_VALIDATION")
    if frequency is not None:
        if frequency not in ("0", "1"):
            raise ValueError("DS41_NORMALIZE_ROUTE_FREQUENCY_VALIDATION must be 0 or 1")
        env["LUCE_DS41_NORMALIZE_ROUTE_FREQUENCY"] = frequency
    block = env.get("DS41_DRAFT_BLOCK_VALIDATION")
    if block is not None:
        if block not in ("0", "2", "3", "4", "5"):
            raise ValueError("DS41_DRAFT_BLOCK_VALIDATION must be 0, 2, 3, 4 or 5")
        env["LUCE_DS41_DRAFT_BLOCK_SIZE"] = block
    paired = env.get("DS41_DRAFT_CONFIDENCE_VALIDATION")
    if paired is not None:
        if paired not in ("0", "1"):
            raise ValueError("DS41_DRAFT_CONFIDENCE_VALIDATION must be 0 or 1")
        env["LUCE_DS4_ADAPTIVE_WIDTH"] = paired
        env["LUCE_DS4_CONFIDENCE_WIDTH"] = paired
    # Fixtures control their own synthetic data. Never load a model/server.
    return subprocess.run([str(binary)], env=env, cwd=root).returncode


if __name__ == "__main__":
    raise SystemExit(main())
