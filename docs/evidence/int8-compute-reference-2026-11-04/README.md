# INT8 library compute reference and MMQ scaling audit

Standalone small probe `bench/int8_compute_reference.cpp`, no model change, stack installation or production integration. Three shapes, same TN weight convention as BF16 reference; I8 operands, I32 accumulation/output, alpha1/beta0. `operations=2*M*N*K` counts multiplication plus addition as two integer operations. Compare operation rates, not model accuracy or interchangeable activation policies.

|M,N,K|rocBLAS TOP/s|Lt TOP/s|rocBLAS ms|Lt ms|
|---|---:|---:|---:|---:|
|2048,2048,2048|22.729369|22.414048|0.755845|0.766478|
|4096,4096,4096|23.165116|21.811044|5.933014|6.301347|
|2304,256,5120|24.391406|23.122901|0.247620|0.261204|

RocBLAS default and one Lt algorithm selected from six available heuristics (request up to16), no broad sweep. Warm alternating library order; at least three~250ms windows until>=600ms/library. Actual per-library sustained totals743–846ms/case. One sharedGPUflock spans compilation and gdb execution; gdb exits normally. Source/build command/raw log preserved. Session40210 terminal0, lease released immediately. No further tests.

Deterministic nontrivial integer operands in[-3,3]. Worst possible absolute dot9*K<=46,080 proves no I32 overflow. For each library:64 independent INT64-reference dot samples exact, every output within bound, and full matrix checksum equals the independent identity sum_k(sum_m A_mk)*(sum_n B_kn). Entire rocBLAS/Lt output matrices equal. Negating every inputB value negates every output exactly. Integers are finite by representation; the full bound check is stronger than a floating finite test. This is not a full CPU dot oracle at every coordinate.

Read-only power/clock polling every250ms, unchanged driver policy `auto`. Across setup AND compute, sensor-reported power19.493–53.664W, clock600–1660MHz, temperature28–39C. Sampling window5.54seconds; raw trace adjacent. No forced clock/power/profile change. The earlier BF16 trace reached2443MHz, so these aggregate ranges should not be normalized into a per-cycle hardware peak or used to infer an isolated cause of frequency differences.

Relative to the earlier BF16 tested rates, INT8 rocBLAS is~0.93x for2048square,1.19x for4096square and1.22x for the expertGU shape. Neither library demonstrates a2x arithmetic-rate advantage under this setup. This is a library reference, NOT proof of native integer-WMMA instruction peak or a universal hardware limit. The test does not inspect emitted vendor shader instructions and does not claim every vendor path uses WMMA.

## Why the existing MMQ pipeline differs from raw integer GEMM

- `ggml-cuda/mmq.cuh:4318` maps IQ2_XXS to `load_tiles_iq2_xxs` and the Q8_0/Q8_1 integer MMA routine. `vec_dot_q8_0_q8_1_mma` around1787–1850 creates a new I32 tile for EACH K32 group, then converts/scales every result into whole-K F32 sums. AtK5120 this is160 separate scaled reductions/output. Each16x16 output fragment includes eight I32→F32 conversions and scale multiplications/F32 accumulation perK32; the existing Gufo-derived `mmb-w8a8.cuh:145–155` makes two integer WMMA calls then eight scaled F32 updates explicitly. Floating updates, scale loads and temporary integer state can consume issue bandwidth/registers even when scalar operation counts look small compared to matrix operations.
- In contrast, BF16 `mmb.cu:310–334` keeps its F32 WMMA accumulators across ALL K after weight decoding into the LDS tile. K256 is the codec block size, not the BF16 accumulation boundary.
- IQ2's256-weight codec block has eight independent K32 scales. ActivationQ8 scales also vary byK32. Merging these into one K256 integer dot without applying independent factors is generally wrong. Absorbing all IQ2 scale factors into I8 weights is not exact in general; codebook magnitudes times local scale can exceed127. Changing activation scale granularity or requantizing weights is a numerical-policy change requiring separate quality qualification.
- Q2_K additionally has affine scale/minimum terms per16 weights (`mmq.cuh` around2570–2650), requiring corrections. The tested Q2 MMQ128 requested70,144BLDS>65,536, so the production selector uses a smaller feasible tile. These are additional differences from a plain raw integer GEMM.
- The prior actual8192 MMQ pipeline measured289/374ms versus231/273ms BF16 for uniform/hot routing. It also loses fused GU and includes routing/quantization/activation work. That result does NOT isolate F32 scaling as the sole/dominant bottleneck; no such component-profile claim is made. The source explains why raw INT8 TOP/s cannot be transferred directly to compact FFN throughput. That known-slower MMQ experiment was not repeated here.

Interpretation: raw tested INT8 library throughput remains~23–24TOP/s, and block-scaled MMQ adds work absent from that reference. Neither observation supplies a demonstrated route to the working~29useful-operations-T/s target. This is evidence about tested paths, not a proof the target is physically impossible. No model precision change or further kernel tuning follows automatically.
