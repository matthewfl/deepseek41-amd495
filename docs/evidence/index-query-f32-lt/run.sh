#!/bin/bash
set -euo pipefail
exec 9>"$HOME/.cache/ds41-gpu.lock"
flock -w60 9
cd "$HOME/.cache/ds41-runs/index-query-f32-lt"
timeout 120 /opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 control.cu -lhipblas -lhipblaslt -o control >build.log 2>&1
timeout 90 gdb -batch -ex run -ex 'thread apply all bt' --args ./control >gdb.log 2>&1
