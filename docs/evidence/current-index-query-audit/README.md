# Current scalar indexer query: real, but small global ceiling

Source/profile-only audit. No build, GPU run or runtime edit.

The latest full4×128K profile (`four128k-fused64-marker-profile-v1/analysis.json`) still selects the exact scalar `Cijk_Alik_Bljk_BSS_BH_MT64x32x8...LDW0_FMA...ISA000...` index-query symbol. A fresh bounded census of its SDK rows inside the profile clock bracket yields **796calls /6.113150443s**, matching the profile aggregate. This is2.407% of254.019506442s dense GEMM and0.542% of1128.678228133s wall. This projection is distinct from the downstream indexer scorer's40.833s.

Source chain in current main: `deepseek4_graph.cpp:2198` builds indexer_q_b4096×1280 times normalized queries; `LUCE_DS41_INDEXER_F32_PREC=1` in the recorded launcher sets explicitF32 precision before RoPE/QAT/top-k. `ggml-cuda.cu:2663` decodes MXFP8 weights exactly to BF16, rounds input activations to BF16, and `:2682` declines BF16 output for explicitF32 precision. The resulting `:2697` GemmEx therefore uses BF16 operands, F32 accumulation and **F32 output**, selecting the scalar library kernel. Output rounding must remain F32. The existing F16_LT dispatch refuses BF16/MXFP8 and does not reach this branch; no new BF16/F32 Lt integration is present.

Census (global gridX16384,WG256,gridZ1 throughout):

| GridY | Calls | Seconds | Shape scope |
|---|---:|---:|---|
|64|768|6.024440323|FullN2048 in this2048-row profile|
|32|12|0.041142760|First-scoredN1023 source path, prior role/source audit|
|4|4|0.001520440|Tail bin:97..128 columns from grid alone|
|20|4|0.007239520|Tail bin:609..640|
|36|4|0.014601160|Tail bin:1121..1152|
|52|4|0.024206240|Tail bin:1633..1664|

Grid-only bounds are intentionally not reported as exact tail N arguments. N1023/2048 account for780calls/6.065583083s; the four other bins total0.04756736s.

**Existing positive alternative is already measured**, not a new hypothesis: [index-query-f32-lt control](../index-query-f32-lt/README.md), source `bench/index_query_f32_lt_control.cu`. BF16 A/B, F32 C/D, F32 compute, identical TN strides; installed zero-workspace Lt algorithm4 MT96×96×32 has81static BF16WMMA instructions in its pinned library object. Full4.19M/8.39M outputs passed NMSE~1.01e-16/maxabs5.96e-8 against scalar;64independent FP64 dyadic spots exact. Four ABBA windows measured N1023 scalar3.368–4.366ms vsLt0.5463–0.5466ms, N2048 scalar6.777–6.865 vsLt1.1437–1.1452ms. It preserves F32 output and does not introduce BF16 output rounding. Production native maps use `/opt/rocm/lib/librocblas.so.5.2` and `libhipblaslt.so.1.2`; receipt pins the prior selected codeobject hash. No claim of a current full-operation/model retest follows from the old GEMM-only fixture.

Even transferring6× gain to the qualified780calls saves only~5.055s (~0.448%wall). Infinite speed across **all** scalar query calls cannot save more than6.113s. Existing conversions remain required and outside the old GEMM control. A future narrow whitelisted Lt integration could be easy cleanup, but would still require actual GGML conversion/placement/owner/capture and selected-ID/model-quality gates. Do not repeat heuristic discovery or call this a material path to1000TPS. Close for now, without implementation.
