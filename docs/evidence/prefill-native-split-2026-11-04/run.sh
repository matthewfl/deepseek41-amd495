set -eu
cd /home/llm-server/ds41-four-stream-ffn
base=/home/llm-server/.cache/ds41-runs/prefill-native-split/baseline
variant=/home/llm-server/.cache/ds41-runs/prefill-native-split/variant
build=/home/llm-server/ds41-adaptive-runtime/build/server
mkdir -p "$base/lib/ggml-hip"
cp -a "$build"/runtime/deps/llama.cpp/ggml/src/libggml*.so* "$base/lib/"
cp -a "$build"/runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so* "$base/lib/ggml-hip/"
python3 bench/build_prefill_ffn_bn32.py --build "$build" --baseline-lib "$base/lib" --output "$variant" --geometry native-split
objcopy --dump-section .hip_fatbin="$variant/fatbin" "$variant/mmb-native-split.o"
/opt/rocm/lib/llvm/bin/clang-offload-bundler -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx1151 -input="$variant/fatbin" -output="$variant/gfx1151.hsaco"
/opt/rocm/lib/llvm/bin/llvm-readobj --notes "$variant/gfx1151.hsaco" > "$variant/kernel-metadata.txt"
hipcc -O3 -UNDEBUG -DGGML_USE_HIP -DDS41_PREFILL_MEMBER_ROWS=2048 -DDS41_PREFILL_NATIVE_EXPERTS=48 -DDS41_PREFILL_EXTRA_NATIVE_GU=1 --offload-arch=gfx1151 -std=c++20 -Iruntime/deps/llama.cpp/ggml/src -Iruntime/deps/llama.cpp/ggml/include bench/prefill_ffn_four_chunks.cpp -L"$base/lib" -L"$base/lib/ggml-hip" -Wl,-rpath,"$base/lib" -Wl,-rpath,"$base/lib/ggml-hip" -lggml -lggml-base -lggml-hip -o "$base/benchmark"
DS41_FFN_NATIVE_DIR=/home/llm-server/.cache/ds41-runs/prefill-native-big-payloads DS41_FFN_OUTPUT_DUMP="$base/output.bin" LD_LIBRARY_PATH="$base/lib:$base/lib/ggml-hip:/opt/rocm/lib" timeout 180s "$base/benchmark" --run > "$base/results.log" 2>&1
DS41_FFN_NATIVE_DIR=/home/llm-server/.cache/ds41-runs/prefill-native-big-payloads DS41_FFN_OUTPUT_DUMP="$variant/output.bin" LD_LIBRARY_PATH="$variant/lib:$variant/lib/ggml-hip:/opt/rocm/lib" timeout 180s "$base/benchmark" --run > "$variant/results.log" 2>&1
cmp "$base/output.bin" "$variant/output.bin"
sha256sum "$base/output.bin" "$variant/output.bin" > /home/llm-server/.cache/ds41-runs/prefill-native-split/output-sha256.txt
