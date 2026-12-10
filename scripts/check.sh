#!/usr/bin/env bash
# Build and run CPU-only source/codec/lifecycle checks; no model or GPU jobs.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
jobs="${DS41_BUILD_JOBS:-32}"
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    printf 'DS41_BUILD_JOBS must be a positive integer\n' >&2
    exit 2
fi
# CPU fixtures exercise real pinned allocations, including 64 MiB arenas.
# Reject an insufficient inherited limit before building or spawning tests.
python3 - <<'PYTHON'
import resource
import sys

soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
minimum = 256 * 1024 * 1024
if soft != resource.RLIM_INFINITY and soft < minimum:
    def describe(value):
        return "unlimited" if value == resource.RLIM_INFINITY else str(value) + " bytes"
    sys.exit("CPU checks require a memlock limit of at least 256 MiB or unlimited; "
             f"soft={describe(soft)}, hard={describe(hard)}. "
             "Raise the shell limit before running scripts/check.sh; "
             "see CONTRIBUTING.md (CPU checks).")
PYTHON
cmake -S "$root" -B "$root/build/cpu" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDS41_BUILD_SERVER=OFF -DDS41_BUILD_TESTS=ON -DDS41_BUILD_GPU_TESTS=OFF -DDS41_BUILD_BENCHMARKS=OFF
cmake --build "$root/build/cpu" --parallel "$jobs"
ctest --test-dir "$root/build/cpu" -L cpu --output-on-failure
