#!/usr/bin/env bash
# Build and run CPU-only source/codec/lifecycle checks; no model or GPU jobs.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
jobs="${DS41_BUILD_JOBS:-32}"
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    printf 'DS41_BUILD_JOBS must be a positive integer\n' >&2
    exit 2
fi
cmake -S "$root" -B "$root/build/cpu" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDS41_BUILD_SERVER=OFF -DDS41_BUILD_TESTS=ON -DDS41_BUILD_GPU_TESTS=OFF -DDS41_BUILD_BENCHMARKS=OFF
cmake --build "$root/build/cpu" --parallel "$jobs"
ctest --test-dir "$root/build/cpu" -L cpu --output-on-failure
