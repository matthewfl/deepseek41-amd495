#!/bin/bash
set -euo pipefail
exec 9>"$HOME/.cache/ds41-gpu.lock"
flock -w60 9
base="$HOME/.cache/ds41-runs/gu-k16-sustained"
out="$HOME/.cache/ds41-runs/gu-k16-delivery-att"
export LD_LIBRARY_PATH="$base:$HOME/.cache/ds41-runs/iq2-gu-att/provider:$HOME/.cache/ds41-runs/prefill-gu-counters/provider:$HOME/.cache/ds41-sdk-attach-7.14/lib:/opt/rocm/lib"
timeout 120 python3 "$HOME/.cache/ds41-sdk-attach-7.14/bin/rocprofv3" --rocm-root "$HOME/.cache/ds41-sdk-attach-7.14" --att true --att-library-path "$HOME/.cache/ds41-runs/iq2-gu-att/provider" --att-target-cu 1 --att-simd-select 0 --att-buffer-size 67108864 --att-shader-engine-mask 1 --kernel-include-regex 'diagnostic_gu<(3|4)>' --kernel-iteration-range 1 --kernel-trace --disable-signal-handlers true --output-format csv --output-directory "$out" --output-file delivery -- "$base/gu-ablation" >"$out/driver.log" 2>&1
