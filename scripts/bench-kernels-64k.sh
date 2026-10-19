#!/usr/bin/env bash
set -euo pipefail
runtime_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$runtime_root"
exec flock -n "$runtime_root/../llm-lab/run/suite.lock" \
    timeout --kill-after=15 "${DS41_KERNEL_TIMEOUT:-180}" \
    scripts/native-python.sh experiments/benchmark_synthetic_context.py "$@"
