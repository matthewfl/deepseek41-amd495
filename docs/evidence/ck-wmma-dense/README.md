CK WMMA dense projection control — SOURCE ONLY

One installed header-only CK instance from the official [BF16 WMMA example](https://github.com/ROCm/composable_kernel/blob/develop/example/01_gemm/gemm_wmma_bf16.cpp):64×128×64,128threads, one prefetch stage, BF16 inputs/output,F32 accumulation/C-shuffle. No tuning sweep or alternative precision. Local `/opt/rocm/include/ck/ck.hpp` and `host_utility/device_prop.hpp` explicitly recognizegfx1151; v3 support similarly recognizesgfx11 but rejects BF16 split-K atomics. This control uses non-split-K official instance only.

Exact attention projection shapes, token rows2048 and8192:

- Q-B: CK M=rows,N32768,K1280.
- Output-B: CK M=rows,N5120,K8192.

CK A=row-major activations[rows,K],B=column-major weights[K,N],C=row-major[rows,N]. These are exactly the same physical allocations/strides as existing GGML activations[K,rows],weights[K,N],output[N,rows]. rocBLAS control uses existing TN convention. No transpose/materialization or BF16 conversion included: this isolates the already-converted GEMM path, not complete MXFP8 projection latency.

Deterministic BF16 dyadic operands; all output elements finite and full NMSE vs rocBLAS,64 independent FP64 dots roundedBF16. Quality assertions remain strict; any failure stops timing. Four ABBA timing windows per shape, at least300ms/window, warmed HIP events and same kernel/operands. Host/reference validation excluded from events. Largest2048/8192Q-B output is128/512MiB; each shape frees allocations before next. No model payload, installation, production edit, or universal hardware ceiling claim.

Prepared invocation (NOT YET RUN):

```
python3 bench/run_ck_wmma_dense.py --run --output ~/.cache/ds41-runs/ck-wmma-dense
```

Driver acquires the shared lock nonblocking. One header-heavy HIP TU, expected30–100s compile, then bounded GDB four-shape control (~5s event windows plus validation). Compile timeout100s/run90s. No build/GPU execution occurred during preparation.

Local evidence avoids repeating rejected paths: `docs/evidence/amd-bf16-stage8-2026-11-04` tested AMD blog stage8 BF16 adaptation and found19.56TF/s versus19.67TF/s rocBLAS on outputB2048; square-only gain did not qualify it. Existing rocBLAS/Tensile and exhaustive Lt controls are already measured; Tensile is not an independent new engine. rocWMMA supportsgfx1151 in current bundled headers but is a fragment API, not automatically a tuned GEMM. CK offers an actual reusable LDS/prefetch/C-shuffle GEMM pipeline; source support does NOT establish35TF/s or speedup.
