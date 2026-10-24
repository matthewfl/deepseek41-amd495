#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
jobs="${DS41_BUILD_JOBS:-32}"
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    printf 'DS41_BUILD_JOBS must be a positive integer\n' >&2
    exit 2
fi
cmake -S "$root" -B "$root/build/server" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDS41_BUILD_SERVER=ON -DDS41_BUILD_GPU_TESTS=OFF -DDS41_BUILD_BENCHMARKS=OFF
cmake --build "$root/build/server" --target ds41-server ds41-checkpoint-converter --parallel "$jobs"
