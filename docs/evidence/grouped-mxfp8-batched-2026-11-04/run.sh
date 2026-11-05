set -eu
cd /home/llm-server/ds41-grouped-output-batched
run=/home/llm-server/.cache/ds41-runs/grouped-mxfp8-batched
build=/home/llm-server/ds41-adaptive-runtime/build/server
base=$run/baseline
variant=$run/variant
mkdir -p "$base/lib/ggml-hip"
cp -a "$build"/runtime/deps/llama.cpp/ggml/src/libggml*.so* "$base/lib/"
cp -a "$build"/runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so* "$base/lib/ggml-hip/"
python3 bench/build_grouped_mxfp8_blas.py --build "$build" --baseline-lib "$base/lib" --output "$variant"
hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 -Iruntime/deps/llama.cpp/ggml/src -Iruntime/deps/llama.cpp/ggml/include bench/mxfp8_grouped_blas.cpp -L"$base/lib" -L"$base/lib/ggml-hip" -Wl,-rpath,"$base/lib" -Wl,-rpath,"$base/lib/ggml-hip" -lggml -lggml-base -lggml-hip -o "$run/benchmark"
for n in 512 2048; do
 DS41_GROUPED_N=$n DS41_GROUPED_OUTPUT_DUMP="$base/output" LD_LIBRARY_PATH="$base/lib:$base/lib/ggml-hip:/opt/rocm/lib" timeout 120s gdb --return-child-result -q -batch -ex 'set auto-solib-add off' -ex run -ex 'thread apply all bt 8' --args "$run/benchmark" --run > "$base/n$n-gdb.log" 2>&1
 grep -q 'exited normally' "$base/n$n-gdb.log"
 DS41_GROUPED_N=$n DS41_GROUPED_REFERENCE_PREFIX="$base/output" DS41_GROUPED_OUTPUT_DUMP="$variant/output" LD_LIBRARY_PATH="$variant/lib:$variant/lib/ggml-hip:/opt/rocm/lib" timeout 120s gdb --return-child-result -q -batch -ex 'set auto-solib-add off' -ex run -ex 'thread apply all bt 8' --args "$run/benchmark" --run > "$variant/n$n-gdb.log" 2>&1
 grep -q 'exited normally' "$variant/n$n-gdb.log"
done
