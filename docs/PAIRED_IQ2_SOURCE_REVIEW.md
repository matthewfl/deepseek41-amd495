# Paired IQ2 gate/up source review

The paired path reuses existing MMB WMMA math, MMID task construction and storage
helpers. Its IQ2 packed register prefetch duplicates the qualified single path
for separate gate/up payloads. The DS4 epilogue must call the existing
`ggml_cuda_op_swiglu_ds4_single`: gate is upper-clamped only, up is clamped at
both signs, then silu(gate)*up. Read limit from the GLU op; do not hardcode10 or
substitute ordinary SwiGLU. Routing weights remain at the existing down/output
boundary, and hidden BF16 conversion remains after F32 GLU.

Requested guards were applied by the engine owner: validate op before reading
GLU subtype, require explicit DS4 paired flag and compiled IQ2 prefetch, exact
K5120/M2304/E384/top6/inputgroups1/N8192..16384 even if a broader Qwen profile is
set. Identical activation/ID tensor identity, weight shape/strides, direct GLU
sources and existing pointer-table refusal remain essential. Existing optimizer
can_fuse/consumer checks must protect gate/up intermediates; BF16-only hidden
tagging must exactly mirror supported fused execution, never assume every F32
GLU buffer already holds BF16.

BM64/BN128 paired geometry has36,864B LDS and64F32 accumulator registers, the
same structural totals as two separate single-matrix BM128 tile evaluations
(one at a time). Raw prefetch is~12registers/thread. Small BM64/BN64 uses27,648B
LDS and32accumulator registers. Pairing halves output rows per tile, so M2304
uses36paired CTAs versus2×18single CTAs: global B tile load count does not
necessarily decrease. The clear reduction is two large F32 intermediate writes
and GLU reads (~1.688GiB per8192band), standalone GLU and duplicate route/task
construction. Measure the complete FFN rather than predicting a2× B-traffic cut.

A root-authorized bounded follow-on changes only the large tile to BM128,
BN128,WTM32,WTN64. It covers four32-row wave groups and two64-column wave groups;
gate/up together need128F32 accumulator registers. Two A stages plus B consume
55,296B LDS; the per-wave8KiB epilogue staging fits in the B allocation. Raw IQ2
prefetch is~24registers/thread. Existing tail guards and ceil(M/128) row grid
remain valid. Keep the small BN64 path at the qualified BM64 geometry.

The hardware resource query in `records/paired-resource-device-attributes.json`
is read-only HIP API metadata, no kernel dispatch or build. It reports65,536B
shared memory per block and per multiprocessor, and196,608 32-bit registers per
block/multiprocessor. Sysfs reports lds_size_in_kb64, SIMDperCU2, maxwaves/SIMD16.
AMD's published physical WGP specifications instead list128KiB LDS and768KiB
VGPR file for gfx1151. Do not conflate WGP, CU and HIP resource-accounting units.
Source: [ROCm7.2 GPU hardware specifications](https://rocm.docs.amd.com/en/docs-7.2.0/reference/gpu-arch-specs.html).

Therefore36,864B and55,296B both exceed half of HIP's exposed64KiB pool, but no
occupancy improvement/preservation is promised from that fact alone. The
hypothesis that minblocks2 forcibly caps128VGPR was unverified; the actual
resource budget is larger and AMD launch-bound translation matters. The isolated
`(DS4 && BM==128 ? 1 : 2)` bound is appropriate to test, but actual compiled
VGPR/scratch/LDS metadata and the single measured big-only candidate decide.
A rough peak of128acc +24raw +64WMMAoperand +16activation-prefetch registers plus
metadata approaches256; spilling is possible even though the accumulators alone
fit. Avoid retaining an additional full set of fragments or altering old kernels'
launch bounds globally.

The oracle compares complete hidden F32 and post-cast BF16 plus Q2 down/combine
against qualified separate MMB+official DS4 GLU, with distinct gate/up weights,
clamp crossings/extreme negative gates, limits other than10, duplicate/skew/empty
experts, row/route tails and graph replay. Arithmetic should remain bit-identical
to that qualified BF16 path; this does not imply equality to legacy Q8_1 MMQ or
quality approval of the bootstrap checkpoint.
