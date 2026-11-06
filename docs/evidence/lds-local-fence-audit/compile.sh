#!/bin/sh
set -eu
cd "$(dirname "$0")"
/opt/rocm/llvm/bin/clang --version > compiler-version.txt
for format in ir isa; do
 if [ "$format" = ir ]; then extra=-emit-llvm; output=probe.ll; else extra=; output=probe.s; fi
 /opt/rocm/llvm/bin/clang -x hip --cuda-device-only --offload-arch=gfx1151 \
   -nogpuinc -nogpulib -O3 -std=c++17 -S $extra probe.hip -o "$output"
done
sha256sum probe.hip probe.ll probe.s /opt/rocm/llvm/bin/clang > hashes.txt
