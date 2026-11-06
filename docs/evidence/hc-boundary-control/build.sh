#!/bin/sh
set -eu
repo=$(git rev-parse --show-toplevel)
root=/home/llm-server/ds41-adaptive-runtime/runtime/deps/llama.cpp/ggml
out=/home/llm-server/.cache/ds41-runs/hc-boundary-control
cd "$out"
flock -w 300 /home/llm-server/llm-lab/run/suite.lock timeout 180s \
 /opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 --save-temps \
 -DGGML_USE_HIP -DGGML_SHARED -DGGML_BACKEND_SHARED -D__HIP_PLATFORM_AMD__ \
 -I"$root/include" -I"$root/src" -I"$root/src/ggml-cuda" \
 -I/home/llm-server/ds41-adaptive-runtime/runtime/hip_compat \
 "$repo/bench/hc_boundary_control/control.cu" -lhipblas -o control > build.log 2>&1
