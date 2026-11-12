# DSpark reference parity audit and activation QAT ablation

This is a historical numerical investigation. Current defaults and end-to-end
measurements are documented in [benchmarks](benchmarks.md).

Subsequent work adds [optional near-tie acceptance](speculation-near-tie-acceptance.md).
It is disabled by default and deliberately relaxes greedy verification; the
reference-parity results below describe exact acceptance.

## Current result and limits

The speculation investigation is complete. The corrected native drafter matched
**325/325 official-reference greedy predictions across 65 captured windows**.
On the 64 windows with actual target labels, both native and reference predicted
the next target token correctly **62/64 times (96.875%)**. This supports reference
parity on these observed streams, rather than a claim of universal equivalence.

The best tested configuration uses corrected reference arithmetic and the
existing fixed width of three (seed plus two candidates). It reached **10.96
sustained decode TPS after a cold 64K prompt and 14.76 TPS on a cached
continuation**. The 15 TPS objective was not reached. The investigation therefore
fulfills the explicitly allowed reference-parity outcome, not the speed target.

| Configuration | Cold sustained decode TPS | Cached continuation TPS |
|---|---:|---:|
| Previous arithmetic, adaptive width capped at five | 11.03 | 12.57 |
| Corrected reference arithmetic, adaptive cap five | 9.05 | 10.65 |
| Corrected reference arithmetic, fixed width three | **10.96** | **14.76** |

Cold prompts contain 65,536 tokens and produce 128 outputs; continuation requests
reuse 65,663 cached tokens, add nine, and produce 64 outputs. Sustained rates
exclude the first output supplied by prompt processing. The best continuation's
server-reported rate is 14.9946 TPS (displayed as 15.0 by rounded native logging),
which is also below 15. Cold prefill was 511.49 TPS. These are single-active-stream
measurements with two configured slots and 32 CPU threads, not concurrency or
all-prompt guarantees. Generated streams differ between trials, so these timings
do not isolate the causal effect of individual numerical corrections.

Committed timing evidence: previous arithmetic (archived: `docs/measurements/speculation64k-q5-control-20261023.json`),
corrected adaptive (archived: `docs/measurements/speculation64k-reference-q5-20261023.json`), and
corrected fixed width (archived: `docs/measurements/speculation64k-reference-fixed3-20261023.json`).
All three completed under GDB with clean exits; diagnostic captures followed,
rather than overlapped, timed measurements.

The 65-window reference screen (archived: `docs/measurements/dspark-reference-screen65-20261023.json`)
uses official checkpoint DSpark Python methods, eager equation-compatible
wrappers for TileLang operations, GPU-built RoPE frequencies, and original
vocabulary/Markov heads. It does not run the original compiled production
kernels or compare the full target against an unquantized DeepSeek model.
Residual hidden-state differences and additional expert activation arithmetic
remain; universal bitwise identity is not claimed.

A common-head comparison on the same 64 inputs (archived: `docs/measurements/dspark-reference-control64-20261023.json`)
finds the corrected path matches 320/320 reference tokens, versus 318/320 for a
rebuilt original-numerics control. Both controls match all first proposals and
achieve the same 62/64 actual-target accuracy. The two old-control misses rank
the reference token second. Thus the remaining throughput shortfall cannot be
attributed to inferior first-proposal quality on this screen. This control uses
rebuilt original arithmetic settings, not a byte-identical historical binary.

The normal manual launcher now selects the qualified profile when MTP is enabled:
`LUCE_DS4_SPEC_Q=3`, `LUCE_DS4_ADAPTIVE_WIDTH=0`,
`LUCE_DS4_CONFIDENCE_WIDTH=0`, `LUCE_DS41_DSPARK_REFERENCE_LINEAR=1`,
and `LUCE_DS41_DSPARK_INPUT_RMS=0`. Reference Linear implies the attention QAT
and reference RoPE branches. Run `scripts/serve.sh` manually and stop with Ctrl-C;
no automatic startup is installed. Raw native defaults remain available for
controlled comparisons. No further performance implementation is part of this
completed speculation-only investigation.

The sections below retain the detailed numerical investigation, including
historical ablations. Where early CPU-frequency reference numbers appear,
the corrected GPU reference and final screen above supersede them.

This work targets speculative decoding only. The main DeepSeek model, its
expert quantization, learned indexer and ordinary attention kernels are
unchanged. The local official checkpoint's `inference/model.py` and
`inference/kernel.py` are the reference.

The initial read-only audit found the following alignment to be intentional:

- Official DSpark consumes the mean HC stream before target layers 37, 38 and
  39. Prepared metadata maps these to native post-layer captures 36, 37 and 38.
  This is equivalent for this checkpoint because Engram updates occur only at
  layers 1 and 14, not between these captures and their readers.
- The drafter input block is the pending seed followed by mask tokens. Its
  hidden row `i` predicts candidate `i+1`, with the Markov bias conditioned on
  the preceding proposed token. The native dummy row and row-skipping chain
  preserve that indexing.
- Greedy acceptance compares draft token `i+1` with target output row `i`.
  Commit retains the seed and accepted draft prefix. The corrective or bonus
  token is returned but remains pending until the next target round.
- Only accepted target feature columns enter the next drafter context. The
  native confidence head reads the HC-collapsed state before output RMSNorm;
  the tied vocabulary head reads the normalized state.

These are source-level findings, not proof of complete numerical equivalence.
Target batch-versus-sequential parity and actual acceptance remain separate
measurements.

## Missing reference activation simulation

Official DSpark attention calls `act_quant(..., block_size=32,
scale_fmt="ue8m0", inplace=True)` on three values: the projected context KV,
the draft block KV, and the attention result after inverse RoPE and before the
first output projection. The native drafter previously omitted these calls.
The cached context projector also omitted the context-KV simulation.

The private benchmark switch `LUCE_DS41_DSPARK_REFERENCE_QAT=1` inserts that
reference operation at all four native graph sites. It is disabled by default
until whole-model acceptance and throughput are qualified. All source and
result tensors remain F32 in GGML transport, but the operation reproduces the
reference's BF16 input and BF16 dequantized output:

1. Round input elements to BF16 and take each consecutive 32-element absolute
   maximum, floored at `1e-4`.
2. Multiply that maximum by the FP32 reciprocal of 448, then round the scale
   upward to a power of two using the reference's IEEE exponent/mantissa
   method.
3. Divide by the scale, clamp to `[-448,448]`, and round to E4M3FN with ties to
   even, including its subnormal grid.
4. Multiply by the scale and round the dequantized value back to BF16.

The implementation is a direct arithmetic port of the existing reference,
not an additional quantization proposal. The native operator is
`GGML_OP_DS41_DSPARK_FP8_QAT`; its source is
`runtime/deps/llama.cpp/ggml/src/ggml-cuda/ds41-dspark-qat.cu`. The graph-owned
output has the input's shape and needs no hidden workspace or disk access.
The cached and uncached drafter paths use the same operation.

Another existing numerical difference remains: native feature projection
normalizes captured features before `main_proj`; the official code normalizes
only after projection. The pre-normalization originated as a workaround for
an older ROCmFP4 representation. That historical overflow explanation does
**not** describe the current officially prepared artifact:

- The checkpoint's `mtp.0.main_proj.weight` is F8 E4M3, shape `[5120,15360]`.
  Draft preparation preserves it as native `GGML_TYPE_MXFP8`.
- `ggml-cuda.cu` routes MXFP8 batches of up to eight columns to `mxfp8.cu`,
  which loads FP32 activations directly and accumulates FP32 FMAs.
- Wider batches decode weights to BF16 and cast activations to BF16 for GEMM
  with FP32 accumulation. They do not use the historical FP16 activation path.
- The Q8_1 activation path applies to MXFP4 experts, **not** this MXFP8 context
  projection. In Q8_1, the half-stored scale `amax/127` overflows only at an
  activation maximum around 8,321,040. Its separate half-stored sum can overflow
  at absolute block sums of 65,520; MXFP4's symmetric dot consumes only the
  scale, so overflow of the unused sum is not itself a source of NaNs there.

Positive scale invariance motivates comparing input normalization on and off,
but finite precision and normalization epsilon mean full reference identity
must not be asserted from that argument alone. Private ablation
`LUCE_DS41_DSPARK_INPUT_RMS=0` bypasses the extra input normalization in both
cached and uncached context projection, leaving the existing enabled behavior
as default until measured. Actual captured feature ranges and finite outputs
must be checked before attributing an acceptance difference to this operation.

Expert activation arithmetic remains a separate reference difference: the
original FP4 expert GEMMs use FP8 activations, whereas the existing native
MXFP4 expert path uses Q8_1 activations. The attention-QAT primitive check below
does not validate or replace that expert path.

## Independent small qualification

`tests/runtime/dspark_fp8_reference.py` generates a CPU reference using NumPy
FP32 arithmetic and `ml_dtypes`' independent BF16 and E4M3FN conversions. It
covers random inputs over a broad exponent range, positive and negative FP8
rounding midpoints, subnormal transitions, source-BF16 ties, zeros and scale
boundaries. `bench/dspark_fp8_qat.cpp` evaluates the native operator against
those stored outputs and changes input signs on stable graph storage to check
replay input handling. Only finite test inputs are included.

The host reference deliberately does not reuse the native FP8 rounding helper.
Existing local PyTorch environments could not import because their old
`libmpi_cxx.so.40` dependency is unavailable; repairing those unrelated
installations is not required for this independent CPU dtype check.

Reproduce with the existing CPU reference environment, then the native build:

```sh
~/llm-lab/envs/hnsw-vocab/bin/python tests/runtime/dspark_fp8_reference.py \
  --output ~/.cache/ds41-runs/dspark-reference-qat
cmake --build build/server --target ds41-bench-dspark-fp8-qat -j32
flock ~/.cache/ds41-gpu.lock build/server/ds41-bench-dspark-fp8-qat \
  ~/.cache/ds41-runs/dspark-reference-qat/input.f32 \
  ~/.cache/ds41-runs/dspark-reference-qat/expected.f32
```

Micro-kernel equality validates this activation operation, not the entire
DSpark network. Keep the existing numerical path available for matched
width/context ablations and report acceptance alongside elapsed decode time.

The independent native check passed 132,096 elements over three input-sign
rounds (396,288 comparisons): **zero bit mismatches and zero absolute error**.
Artifacts are retained under `~/.cache/ds41-runs/dspark-reference-qat/`, including
input/reference hashes and native `gpu.json`/`gpu.log`. This equality covers the
QAT primitive only. Existing expert activation arithmetic, weight quantization,
intermediate rounding and other drafter operations remain separate potential
sources of reference differences.

## Captured feature ranges and projector width

The first actual capture at target position 65,745 contains 1,966,080 context
feature elements. All are finite. Without the historical extra input RMS,
the maximum absolute value is 30,019.17 and the RMS is 90.26. None exceeds the
hypothetical FP16 input-overflow threshold; none of its 61,440 consecutive
32-element groups overflows the Q8_1 half scale or half sum. These observations
do not justify retaining input RMS as an overflow workaround for this capture.
They describe context features, not intermediate FFN activations.

The retained machine-readable audit is
`~/.cache/ds41-runs/speculation64k-draft-capture/input-ranges.json`, generated by
`tools/analyze_draft_ranges.py`. With RMS enabled, its CPU estimate has maximum
absolute value 29.41 and RMS approximately one.

Projector evaluation width is another numerical distinction. Serving may append
one to five context columns through the F32 MXFP8 GEMV, whereas replaying an
entire 128-column context uses BF16 GEMM. Neither native route simulates the
FP8 activation quantization performed by the official `Linear` for F8 weights
(`inference/model.py`, `linear`); native post-projection RMSNorm also retains
F32 transport without an explicit BF16 output round. Accordingly, a fresh
uncached replay can differ from a captured cached-context execution even with
identical feature inputs. The attention-QAT toggle does not resolve all these
Linear and intermediate-rounding differences. Compare the replay control
against captured output before interpreting the ablations as complete
reference equivalence.

## Scoped reference-Linear qualification

`LUCE_DS41_DSPARK_REFERENCE_LINEAR=1` is a private, disabled-by-default
qualification mode for the single-device DSpark graph. It also enables the
three explicit attention FP8 simulations, regardless of the separate
`REFERENCE_QAT` setting. Set `LUCE_DS41_DSPARK_INPUT_RMS=0` to match the official
feature-projection equation. These switches do not alter the target model.

The mode applies existing FP8 simulation before quantized Linear operations
and rounds their outputs to BF16 using existing GGML casts. It covers both
cached and uncached main projections, query and KV projections, output
projections, and shared and routed FFNs. It rounds the corresponding RMSNorm,
RoPE, attention, HC collapse and HC residual boundaries where the official
implementation stores BF16. HC coefficient and router calculations remain
FP32. Grouped output-A already receives the explicit attention simulation;
it receives BF16 output rounding rather than another input simulation.

A DSpark-local FFN builder preserves the official placement of routed weights:
FP32 SwiGLU output is multiplied by the route weight before BF16 conversion,
FP8 input simulation and the expert down projection. The original main-model
FFN builders are unchanged. Shared expert and routed down outputs are rounded
to BF16 before FP32 accumulation, and the final combined FFN output is BF16.
The existing MXFP4 backend still introduces its Q8_1 activation representation
after simulation; this is a measured reference approximation, not a claim of
bitwise equality of the full drafter. The qualification mode rejects cluster
splitting, which has not been ported or qualified.

## Raw-confidence lifetime correction

The final raw confidence tensor is a reshape view. Marking only the view as a
graph output did not keep its backing allocation alive in gallocr. A subsequent
normalization temporary could overwrite its first row after the normalized
hidden had already been calculated. The confidence view's backing ancestors
are now also retained as outputs. A CPU allocator regression demonstrates the
overwrite without retention and preserves all values with retention.

The fixed control replay is bitwise equal to the captured normalized hidden
**and raw confidence for all five rows**. The earlier control had a corrupt raw
confidence first row despite identical normalized hidden. Preserved evidence:
`~/llm-lab/cache/dspark-reference-20261022/native-fixed-confidence-qat0-rms1/`.
This fix changes no mathematical operation and is enabled unconditionally.

Four captured-input native replays completed normally and produced finite
outputs. Against the official draft forward on the same inputs, normalized
hidden relative L2 error was 13.508% for the original arithmetic with input
RMS, 13.570% without input RMS alone, 15.246% with reference Linears and input
RMS, and 7.750% with reference Linears without input RMS. The last combination
reduced raw-confidence hidden error from 12.118% to 7.010%. These are one
captured block, not acceptance or serving-throughput measurements; the remaining
error prevents a claim of complete reference parity. All four replays and
`linear-reference-comparison.json` are retained in
`~/llm-lab/cache/dspark-reference-20261022/`.

## Optional replay stage exports

For offline replay only, `LUCE_DS41_DRAFT_TAPS_DIR=/absolute/output/path`
exports existing draft diagnostic taps as contiguous native-endian F32 files
and a `manifest.json` with names and GGML dimensions. NumPy shapes reverse the
`ne` dimensions; dimension zero is contiguous. Exported reshape/view backing
allocations are retained until readback. Without this environment variable,
raw-file export is disabled. These diagnostic readbacks and retained
intermediates must not be used for throughput measurements.

Exports include `fc_out`, `main_x`, `initial_hc`, each `attn_Li`/`ffn_Li`, and
`hcLi`. `stage{2*i}_hc` is after attention, and `stage{2*i+1}_hc` is after FFN;
matching `pre_mix` taps describe the next sub-block's collapse coefficients.
The official per-layer `stage{i}_hc` therefore maps to native `hcLi`, or native
`stage{2*i+1}_hc`.

The first reference-Linear/RMS0 export is bitwise identical to the no-tap replay
at both final outputs. Its relative L2 errors against official intermediates
are 0.00235% for `main_projected`, 0.01014% for `main_x`, and zero for initial
HC. HC error after successive complete draft blocks is 4.47%, 6.44%, and
6.93%. This localizes the first substantial residual inside the first draft
block rather than the captured-feature projection. Evidence and manifests:
`~/llm-lab/cache/dspark-reference-20261022/native-linear1-rms0-taps/` and
`reference-intermediates/` in the same parent directory.

A subsequent sub-block export finds the first attention normalized input
bitwise identical to the official reference. Its attention output differs by
3.126% relative L2, before the routed FFN has run. The first FFN input already
differs by 3.134%, and its output by 4.755%. The existing MXFP4 activation
representation therefore cannot explain the entire residual. The normalized
input taps are `attn_input_Li` and `ffn_input_Li`; evidence is retained in
`native-linear1-rms0-subblock-taps/subblock-comparison.json`.

Attention-only taps further localize the first difference. The first query-B
projection differs from official by only 4.2e-8 relative L2; after RoPE the
query differs by 0.1133%. Block/context KV after FP8 simulation differ by
0.1237%/0.2546%. Raw attention error is 0.3756%, increasing to 1.1506% after
inverse RoPE and FP8 simulation, 1.8140% after grouped output-A, and 3.1256%
after output-B. Final hidden/confidence remain bitwise equal to no-tap replay.

This identifies a concrete numerical boundary rather than attributing all
remaining error to expert activation quantization. The native shared RoPE
implementation derives frequencies from a FP32 root raised in FP64 and
reduces angles modulo 2pi in FP64. The official implementation computes
reciprocal powers and the position outer product in FP32 before complex
rotation. At positions near 65K their finite-precision results differ; later
quantization thresholds can amplify that difference. No RoPE arithmetic was
changed by these diagnostics. Evidence:
`native-linear1-rms0-attention-taps/primitive-comparison.json`.

## Device-correct reference RoPE qualification

A later audit found that the diagnostic reference initially constructed rotary
frequencies on CPU before copying them to GPU. Official generation constructs
them on the default GPU device. The retained `reference-gpu-rope/` run corrects
this oracle; earlier CPU-frequency full-network error percentages are historical
and must not be compared directly with this corrected oracle.

The private reference-Linear mode now selects an FP32-frequency branch of the
existing NORMAL/TAIL RoPE operator for DSpark only. It uses reciprocal FP32
powers, FP32 position multiplication and direct `sinf`/`cosf`, matching the
official equation. The reserved final RoPE parameter selects this arithmetic;
ordinary/main-model nodes remain zero and retain the existing FP64 path.
Fusions that assume the old arithmetic do not consume these reference nodes.
No new operator or GPU kernel family is introduced.

`ds41-bench-dspark-rope` applies both arithmetic modes to the same actual
163,840-element query projection. Against official GPU-generated frequencies,
the existing mode has 2,464 BF16 output mismatches and 0.13575% relative L2
error. The reference mode has **zero mismatches and zero absolute error**.
Evidence: `~/llm-lab/cache/dspark-reference-20261022/rope-tiny.jsonl`.

On the complete captured draft, corrected-oracle normalized hidden error is
12.453% for original arithmetic, 9.769% for reference Linears with old RoPE,
and 9.324% with reference Linears and reference RoPE. The first block's KV is
now bitwise exact; context KV differs by 0.123%, raw attention by 0.101%,
post-attention FP8 simulation by 0.349%, and output-A by 0.610%. Final first
attention output error is 1.698%. Thus this direct arithmetic port closes a
verified primitive gap, but does not establish complete drafter parity or
serving throughput. Outputs are finite; the default numerical path is retained.
Evidence: `native-reference-fp32-rope/reference-comparison.json`.

## Replaying a shared captured corpus

The offline `ds41-replay-draft` CLI accepts either its original capture directory
or a JSON manifest with `cases: [{"name":"case0","capture":"relative/path"}]`.
Relative capture paths resolve against the manifest's directory. Names must be
unique single directory components. Additional fields, including actual target
labels, are preserved in the output manifest.

All cases are validated before HIP initialization: successful captured forward,
matching checkpoint/draft identities, context and model dimensions, capture
layer identities, input file byte counts, and output collisions. One drafter is
loaded for the whole corpus. Graph and context-cache state reset between cases
so unrelated histories cannot leak into one another; weights stay loaded. Each
case writes `OUTPUT/name/hidden.f32`, `confidence_hidden.f32` and `metadata.json`.
The final `OUTPUT/manifest.json` records the source manifest, preserved case
labels, output paths and `model_loads: 1`. The numerical flags apply to the
entire process and are recorded per case. Use separate output directories for
the original and reference arithmetic on the same captured corpus. This is an
offline quality diagnostic, not a serving throughput benchmark.
