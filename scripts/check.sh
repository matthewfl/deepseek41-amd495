#!/usr/bin/env bash
# Build and run CPU-only source/codec/lifecycle checks; no model or GPU jobs.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cmake -S "$root" -B "$root/build/cpu" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDS41_BUILD_SERVER=OFF -DDS41_BUILD_GPU_TESTS=OFF -DDS41_BUILD_BENCHMARKS=OFF
cmake --build "$root/build/cpu" -j32
ctest --test-dir "$root/build/cpu" -L cpu --output-on-failure
