# Existing-kernel prefill review after the decode milestone

Current root64K result is11.725strict decodeTPS and406.5prefillTPS. Its161.24s
prefill includes FFN86.063s, attention55.237s, HCpre7.000s/post2.217s, Engram
apply4.162s.500TPS requires at most131.072s, hence30.17s reduction. Engram
worker read logs overlap attention; they must not be added to these totals.
These root measurements and compact checkpoint are not a global quality approval.

## Avoid repeating known negatives

IQ2_XXS and Q2_K already use WMMA-capable MMQ implementations. The107 switch
`LUCE_ROCMFP2_WMMA_PREFILL` is not a missing magic flag for16/10. Prior large-batch
persistent MMQ scheduling sweeps saved only2–4%; do not repeat those for a30s gap.
The current8192-token expert tile64 is already near-optimal in this new check:
IQ2 tile64/128 is97.20/95.53ms; Q2_K is177.79/184.51ms. Full output hashes match.
A full-model tile128 run is unjustified.

At16384tokens existing MMQ gives IQ2177.09ms and Q2_K367.06ms. Batch doubling
alone reduces aggregate projection time only~3%. The layer-major token cap is
10240 and larger attention/activation scratch needs admission; do not expand the
cap or perform full-model16384 allocation based on this small benefit.

## Substantive existing-kernel candidate: down-only MMB

At8192tokens Q2_K down MMQ175.79ms becomes131.43ms with the existing MMB path
(~25.2%lower). At16384 the down matrix improves367.06→233.29ms. IQ2 gate/up
regresses under MMB (177.09→249.00ms at16384), so the broad Qwen profile is wrong.
Engine commit158a7e0 on `ds41-iq2-loader` adds independent opt-in
`GGML_CUDA_MMB_DS41_Q2K_DOWN=1` for the exact qualified down geometry. Registered
independent expert pointer tables explicitly refuse MMB and retain the MMQ path;
its canonical-table fallback has exactly the baseline full-output hash.

MMB uses BF16 conversion/arithmetic versus Q8_1 in MMQ. It is an explicit numeric
configuration: CPU dequantized-weight reference NMSE5.45e-6 versus1.07e-4 here,
with changed output hash. Lower component error is not full model quality proof.
The expected gain is a material part of FFN time, not a promise to remove30s by
itself. Fresh-server uncached64K confirmation and a quality screen remain needed;
OS page-cache effects can otherwise mimic a matrix speedup.

## Exact IQ2 sign unpack reuse: tested, no gain

The decode dot product already uses AMD byte permutations for sign expansion,
while the prefill IQ2 tile loader still used packed byte compare/subtract.
Engine experiment805010a reuses that existing exact code behind the OFF-by-default
CMake option `GGML_HIP_IQ2_PREFILL_SIGN_PERM` (gfx1151 only). Exhaustive32768grid/
sign pairs cover262144signedbytes exactly. Full projection output hash also matches
baseline exactly. But96.36ms baseline versus97.26ms candidate shows no useful gain.
Leave it disabled; no tuning or full-model run follows that negative result.

## Vendor GEMM feasibility, not an implementation claim

The generic existing `ggml_cuda_mul_mat_id` vendor fallback reads routes to CPU,
synchronizes twice, sorts with nested expert/token/route loops, then re-enters
ordinary matmul per expert. It is not an existing fully GPU-resident grouped path.
Existing MMB is a packed-weight WMMA kernel, not hipBLASLt grouped GEMM.

A bounded16/32-expert decoded16-bit weight group is~0.352/0.703GiB per projection,
plus activations/results. Reuse existing ggml dequant converters and vendor GEMM,
but include decoding, writes, rereads and gather/scatter in any measurement.
All384expanded weights are~8.44GiB per projection: three simultaneously are
~25.31GiB and cannot be casually added to the present pinned baseline/workspace.
Even one whole layer's dequantized cache could consume the required host reserve.

Installed hipBLASLt7.2 `hipblaslt-ext.hpp` exposes GroupedGemm and
`run(deviceUserArgs,stream)` with GPU-resident arguments. That offers a possible
route to variable per-expert row counts without host route reads. Actual gfx1151
algorithm availability and performance are untested. A future bounded fixture
must include source-precision activation QAT/reference semantics, weight decoding,
GPU route metadata and total workspace. Do not assume a dense GEMM-only number
translates into faster MoE execution, or create another handwritten GEMM.

## Evidence and artifacts

- `records/prefill-existing-8192-tiles.json`: four exact-hash tile comparisons.
- `records/prefill-existing-large-crossover.json`: five MMQ/MMB geometry cases.
- `records/prefill-scoped-candidate.json`: scoped flag and registered-table refusal.
- `records/iq2-prefill-sign-cpu.log`: exhaustive exact sign decoding.
- `experiments/check_existing_prefill_projection.cpp`: existing reference-checked
  laboratory fixture, bounded3warmups/11measurements, distinct expert row rotations.
- Build variants are unique libraries relinked from frozen baseline objects;
  no loaded library was overwritten. The lookup-only MMVQ object is from the
  pinned agent and changes no MMVQ math. Engine parent/source locations are recorded
  in build logs. Variant-build scripts refuse existing output objects/directories.

No further full-model result is claimed by this review. Root owns the actual
same-prompt, prefix-cache-zero, memory-admitted server comparisons.

### Additional vendor-path constraints from installed/source code

The installed `hipblasLt::UserArguments` structure includes GPU m/n/k/batch,
A/B/C/D pointers and leading/batch strides; `GroupedGemm::run(deviceUserArgs,
stream)` requires16-byte alignment and an algorithm that loads arguments from
global memory. The installed gfx1151 library has BF16/F16 `_UA_`-named code
objects, but names alone do not establish grouped-solution support. Qualify
`getAllAlgos`/algorithm support for16experts at actual128-route-average geometry;
do not infer support merely because a dense hipBLASLt shape runs.

The ordinary sorted fallback's16-bit branch defaults to **FP16 accumulation and
FP16 output** on gfx1151 unless explicitly requesting32-bit compute. Its existing
`GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F` switch selects F32 accumulation/output; the
BF16 branch uses32-bit compute. A future vendor candidate must preserve declared
accumulation/output boundaries rather than silently inheriting FP16 accumulation.
Official hot experts require BF16/FP8 activation QAT and route-before-down; compact
legacy experts use their declared Q8_1 activation and route-after-down contract.

Existing weight converters cover IQ2_XXS/Q2_K to16-bit storage. No generic CUDA
Q8_1-to-BF16 converter was found in `convert.cu`; preserving the MMQ activation
path in a vendor test needs an explicit small quantized-activation adapter or a
clearly labeled precision variant. MMQ's tiled Q8_1 layout also differs from
plain per-row Q8_1, so reinterpretation as a dense BF16 matrix is invalid.
The existing GPU MMID route sort/gather can be reused, but the grouped GEMM
arguments and zero-row experts still need correct device metadata and bounds.

Dequantizing16experts at a time bounds scratch; it does not automatically reduce
total dequantization bandwidth. A projection over384experts writes~8.44GiB of
16-bit weights and GEMM reads those expanded bytes again, before activation and
output traffic. Include those costs and any amortization over multiple chunks.
If the end-to-end bounded decode+GEMM+gather/scatter operator does not beat the
current packed kernel materially, reject it instead of reporting GEMM-only speed.

### Bounded hipBLASLt GroupedGemm capability gate

Installed ROCm7.2 on gfx1151 returned success but **zero algorithms** from
`getAllAlgos(HIPBLASLT_GROUPED_GEMM)` for BF16 A/B, F32 accumulation **and F32 C/D**,
transpose-A/nontranspose-B. Both16-expert shapes were checked: M2304/K5120/N128
and M5120/K2304/N128. Thus no algorithm could initialize GPU DeviceUserArguments,
and no numeric kernel or timing test was run. This does not establish that BF16
output, other types/layouts, newer library versions, or ordinary GEMMs are
unsupported. The subsequently authorized BF16-output enumeration also returned success
but zero algorithms for both shapes, with F32 accumulation unchanged. Its normal
GDB exit is recorded in `records/hipblaslt-grouped-bf16-output-capability.log`.
Neither tested output type provides a grouped candidate in this installed
library/interface; stop this adapter branch rather than build an unqualified
fallback or report a GEMM-only speed.

The capability pass allocated only16-byte dummy projection buffers plus64MiB
workspace; it did not materialize full matrices, read model weights, or execute
GEMM. `experiments/check_hipblaslt_grouped.cpp --run` contains a bounded follow-up
for up to8 supported F32-output algorithms with deterministic BF16 inputs, sampled
CPU F32-reference checks and3warmups/11event samples. That branch is **untested**
because the capability gate found no candidates. Matrix-only compute would not
include expert dequantization, route gather/scatter or prove model throughput.

The first harness attempt called `getDefaultValueForDeviceUserArguments` before
algorithm initialization; the vendor library asserted on missing hardware state.
The preserved `records/hipblaslt-grouped-userargs-order-error.log` is a harness
ordering error, not unsupported-hardware evidence. The corrected capability pass
is `records/hipblaslt-grouped-capability.log`, exited normally under GDB/flock,
and obtains device user arguments only after successful initialization.
