#!/bin/sh
set -eu
repo=$(git rev-parse --show-toplevel)
out=/home/llm-server/.cache/ds41-runs/iq2-integer-local-fence
cd "$out"
flock -w 300 /home/llm-server/llm-lab/run/suite.lock timeout 180s \
 /opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 --save-temps \
 "$repo/bench/check_iq2_async_ring_local_fence.cu" -o control > build.log 2>&1
