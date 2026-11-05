#!/bin/bash
set -euo pipefail
cd /home/llm-server/.cache/ds41-runs/amd-bf16-stage8
/opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 -mcumode -c stage07_interleave.hip -o stage8.o
objcopy --dump-section .hip_fatbin=fatbin stage8.o
/opt/rocm/lib/llvm/bin/clang-offload-bundler -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx1151 -input=fatbin -output=gfx1151.hsaco
/opt/rocm/lib/llvm/bin/llvm-readobj --notes gfx1151.hsaco > metadata.txt
/opt/rocm/lib/llvm/bin/llvm-objdump -d --mcpu=gfx1151 gfx1151.hsaco > isa.txt
/opt/rocm/bin/hipcc -O3 -std=c++17 --offload-arch=gfx1151 -mcumode -c probe.hip -o probe.o
/opt/rocm/bin/hipcc --offload-arch=gfx1151 probe.o stage8.o -lhipblas -o probe
gdb -q -batch -ex run --args ./probe
