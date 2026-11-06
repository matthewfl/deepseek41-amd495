#!/bin/bash
set -euo pipefail
exec 9>"$HOME/.cache/ds41-gpu.lock"
flock -w300 9
cd "$HOME/.cache/ds41-runs/index-query-f32-lt"
mkdir -p trace
HIP_DUMP_CODE_OBJECT=1 timeout 90 python3 "$HOME/.cache/ds41-sdk-attach-7.14/bin/rocprofv3" --rocm-root "$HOME/.cache/ds41-sdk-attach-7.14" --kernel-trace --disable-signal-handlers true --output-format csv --output-directory "$PWD/trace" --output-file control -- ./control >trace.log 2>&1
