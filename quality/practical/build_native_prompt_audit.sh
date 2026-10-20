#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 4 ]; then
  echo 'usage: build_native_prompt_audit.sh NATIVE_SOURCE_ROOT GGML_CPU_LIB_DIR JSON_INCLUDE_DIR OUTPUT_BINARY' >&2
  exit 2
fi
native_root=$1
ggml_dir=$2
json_include=$3
output_binary=$4
here=$(cd -- "$(dirname -- "$0")" && pwd)
c++ -std=c++17 -O1 -g -ffunction-sections -fdata-sections \
  -I"$native_root/server/src" -I"$json_include" \
  -I"$native_root/server/deps/llama.cpp/common" \
  -I"$native_root/server/deps/llama.cpp/ggml/include" \
  "$here/native_prompt_audit.cpp" \
  "$native_root/server/src/server/chat_template.cpp" \
  "$native_root/server/src/server/tokenizer.cpp" \
  -Wl,--gc-sections -L"$ggml_dir" -Wl,-rpath,"$ggml_dir" \
  -lggml-base -pthread -o "$output_binary"
