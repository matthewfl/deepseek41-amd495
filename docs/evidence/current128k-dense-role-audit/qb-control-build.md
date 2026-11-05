# Actual GGML Q_B control build

Source: bench/check_ggml_qb2048.cpp. Compiled only; execution awaits coordinated GPU window. No model payload, runtime policy or backend edits. First graph compute is exactly one default-precision MXFP8[K1280,M32768] × contiguousF32[K1280,N2048] op; backend performs conversion/GemmEx/promotion. Subsequent reference uses canonical decoded BF16 weights, rounded BF16 activation and ordinary GemmEx, with full67,108,864-element comparison and64 independent decoded-weight FP64 samples. The oracle requires full equality and sampled BF16-rounded absolute error<=.001; this is an unexecuted gate, not a quality result.

Tensor and reference pointer attributes are printed. They are NOT the transient BF16 scratch pointers. Capturing those requires an actual call breakpoint/bench-only observer; no fabricated pointer inference. This standalone graph uses the legacy backend pool, explicitly differing from admitted serving backing. No solution index is forced. The first library kernel is the actual GGML op, later reference kernel must not be confused with it.

Build command (one source, no parallel compilation):

```
libs=/home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1/runtime
repo=/home/llm-server/ds41-iq2-bf16-gu-control
flock -w 60 ~/.cache/ds41-gpu.lock timeout 120s /opt/rocm/bin/hipcc -O2 -std=c++17 "$repo/bench/check_ggml_qb2048.cpp" -I"$repo/runtime/deps/llama.cpp/ggml/include" -I"$repo/runtime/deps/llama.cpp/ggml/src" -L"$libs" -Wl,-rpath,"$libs" -Wl,-l:libggml.so.0 -Wl,-l:libggml-base.so.0 -Wl,-l:libggml-hip.so.0 -lhipblas -o ~/.cache/ds41-runs/ggml-qb2048/check-ggml-qb2048
```

Build handle52978 terminal0. Initial compile caught a host API field naming error (hipPointerAttribute_t uses `type`); source fixed before successful build. No GPU kernel launched. ldd resolves all GGML libraries from the immutable full-profile snapshot; hipBLAS/rocBLAS from installed /opt/rocm.

Execution must explicitly set `LD_LIBRARY_PATH=$libs:/opt/rocm/lib`: executable RUNPATH alone does not override libggml's transitive CPU-library RUNPATH into the mutable main build. This explicit prefix was checked with ldd and resolves **all four** GGML libraries to the snapshot. Preserve that prefix in GDB/SDK launch. Binary SHA256 e2ace0824de83d78ab19ba756e56dd1bc63a0b1aafa2ad03888e10f697249881; source SHA256 d4368fd511fc75e920ab74b0ed11837c40ee85d1b0b08a50bd520d98d10362f0.
