#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cmake -S "$root" -B "$root/build/server" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDS41_BUILD_SERVER=ON -DDS41_BUILD_GPU_TESTS=OFF -DDS41_BUILD_BENCHMARKS=OFF
cmake --build "$root/build/server" --target ds41-server ds41-checkpoint-converter -j32
