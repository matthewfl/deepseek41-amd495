#!/bin/bash
set -euo pipefail
exec 9>"$HOME/.cache/ds41-gpu.lock"
flock -w60 9
cd "$HOME/.cache/ds41-runs/iq2-consumer-b-protocol"
timeout 60 /opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 --save-temps control.cu -o control >build.log 2>&1
/opt/rocm/lib/llvm/bin/llvm-objdump --offloading control >extract.log
/opt/rocm/lib/llvm/bin/llvm-readelf --notes control.0.hipv4-amdgcn-amd-amdhsa--gfx1151 >resources.txt
