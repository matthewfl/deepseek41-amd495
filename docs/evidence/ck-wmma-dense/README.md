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

One conditional v3 alternate (source only)

The old v1 example is not a representative negative test of all CK pipelines. Official [BF16 v3 example](https://github.com/ROCm/composable_kernel/blob/develop/example/01_gemm/gemm_wmma_bf16_v3.cpp) uses128×128×32,256threads/eight waves, MRepeat4/NRepeat2 and compute-optimized intrawave v3. Installed `blockwise_gemm_pipeline_wmmaops_v3.hpp` documents two global prefetch stages, one local prefill/fetch stage, one LDS buffer, and explicit compiler scheduling groups interleaving VMEM/LDS/WMMA. This is a justified structural alternative to v1, not a geometry sweep.

Prepared `--pipeline v3` compiles ONLY that class; default `--pipeline v1` retains ONLY the original class. Try v3 only if v1 is uncompetitive. Unlike the upstream ColA/RowB example, our physical buffers require RowA/ColB, so global transfers are adapted explicitly:

- A logical[M,K] row-major, physical offset `m*K+k`, factors `[AK0,M,AK1]` with AK1=8.
- B logical[K,N] column-major, physical offset `n*K+k`, factors `[BK0,N,BK1]` with BK1=8.
- Both global sources therefore have K1 contiguous, despite opposite logical layouts. Both use cluster `[4,64,1]`, traversal `[row,K0,K1]`, source-vector dimension2, eight BF16 scalars per vector, eight-element LDS K1 store. Cluster product256 equals block size; K0=32/8=4, M/Ntile128 each divide cluster-row64. Each thread loads16halves per input per BK32 (two16B packets); no strided global transpose or extra buffer.
- WMMA64FP32 accumulator values/thread from MRepeat4×NRepeat2; two M-waves×four N-waves equals eight waves. Nominal A+B LDS16KiB before padding/C-shuffle; actual resources require compiler evidence. Keep F32 C-shuffle, as v1, before final BF16 store (official v3 uses BF16 C-shuffle). Split-K fixed1, no atomic path or new arithmetic precision.

```
# Only after a slow v1 result and explicit exclusive window release:
python3 bench/run_ck_wmma_dense.py --pipeline v3 --run --output ~/.cache/ds41-runs/ck-wmma-dense-v3
```

At the source-preparation checkpoint neither option had been compiled or run; completed results follow below. A compilation/support/quality failure remains an honest failed test; it is not permission to change layouts, precision, guards, or test thresholds.


Completed bounded controls (2026-11-04)

Server PID304113 first disappeared and both launcher/control JSON returncodes were0. Only then CKv1 session74520 acquired the shared lock; v3 corrected session57716 followed. Both ended0 with normal GDB exits; all jobs terminal and lock released. No main artifacts modified, installation, model payload or further CK candidate.

| rows | projection | rocBLAS TF/s (v1 control) | CKv1 TF/s | CKv1 ratio | rocBLAS TF/s (v3 control) | CKv3 TF/s | CKv3 ratio |
|---|---|---:|---:|---:|---:|---:|---:|
|2048|Q-B|23.67|18.05|0.763|23.59|18.59|0.788|
|2048|output-B|19.61|16.74|0.854|19.68|10.53|0.535|
|8192|Q-B|23.65|18.93|0.801|24.39|18.25|0.748|
|8192|output-B|20.78|17.89|0.861|20.73|9.94|0.479|

Ratios use average paired ABBA event means, not an absolute hardware ceiling. Different shape runs have separate warmed controls. All full outputs finite, full reference NMSE<=2.93e-10,64 independent FP64 dots rounded BF16 exact per shape. BF16 differences at isolated output-rounding boundaries max0.125/0.25 are explicitly retained, not bitexact claims; outputB8192 was bitexact. These checks cover synthetic dyadic inputs, not model quality.

The first v3 compile86666 failed BEFORE GPU: cluster[4,8,8] split eight K1 values among eight threads, leaving each thread one value, incompatible with requested vector8. Correct cluster[4,64,1] assigns each thread all eight K1 values and two rows; source-vector packet stays16B, geometry/math unchanged. Failed compilation retained. Corrected candidate compiled and passed all checks without changing precision/layout/quality thresholds. The initial descriptor error was ours, not CK unsupported hardware.

Neither tested pipeline improves either actual projection. Reject production integration of these instances. This does not exhaust CK or establish a universal20–24TF ceiling; it provides no demonstrated35TF/s alternative. Additional blind instance tuning is not justified by these controls.
