#!/usr/bin/env bash
set -euo pipefail
runtime_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output_path="${DS41_FP4_PROBE_OUTPUT:-$runtime_root/build/libds41_native_fp4_ffn_probe_v1.so}"
if [[ -e "$output_path" ]]; then
  echo "Output exists; choose a new DS41_FP4_PROBE_OUTPUT to preserve loaded binaries: $output_path" >&2
  exit 2
fi
/opt/rocm/bin/hipcc -shared -fPIC -O3 -std=c++17 --offload-arch=gfx1151 \
  "$runtime_root/native/ds41_native_fp4_ffn_probe.cu" -o "$output_path"
