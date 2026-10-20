#!/usr/bin/env bash
set -euo pipefail
runtime_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ggml_root="${DS41_GGML_ROOT:-/home/llm-server/ds41-lucebox-decode/server/deps/llama.cpp/ggml}"
output_path="${DS41_IQ1_PROBE_OUTPUT:-$runtime_root/build/libds41_iq1_projection_probe_v1.so}"
# Caller must choose a new versioned filename when an old binary is loaded.
if [[ -e "$output_path" ]]; then
  echo "Output exists; choose a new DS41_IQ1_PROBE_OUTPUT to preserve loaded binaries: $output_path" >&2
  exit 2
fi
/opt/rocm/bin/hipcc -shared -fPIC -O3 -std=c++17 --offload-arch=gfx1151 \
  -DGGML_USE_HIP -I"$ggml_root/src/ggml-cuda" -I"$ggml_root/src" \
  -I"$ggml_root/include" "$runtime_root/native/ds41_iq1_projection_probe.cu" \
  -o "$output_path"
