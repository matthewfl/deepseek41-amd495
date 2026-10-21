# Native dense-projection dispatch audit

The official prepared artifact stores the nonexpert attention and shared-expert
matrices as native MXFP8: original E4M3 values plus E8M0 scales. The prior
bootstrap artifact stored these matrices as Q8_0. Header-only inspection confirms
the following representative layer-zero shapes (GGML input/output axes):

| Projection | Input width | Output width | BF16 decode payload |
| --- | ---: | ---: | ---: |
| Query A | 5,120 | 1,280 | 12.5 MiB |
| Query B | 1,280 | 32,768 | 80 MiB |
| KV | 5,120 | 512 | 5 MiB |
| Output A | 4,096 | 1,024 × 8 groups | 64 MiB |
| Output B | 8,192 | 5,120 | 80 MiB |
| Shared gate/up, each | 5,120 | 2,304 | 22.5 MiB |
| Shared down | 2,304 | 5,120 | 22.5 MiB |

These payloads sum to 309 MiB per layer and numerical band, before indexer and
compressor projections. They describe temporary decode traffic, not a resident
allocation or a measured bottleneck. Output A uses grouped projections; its
physical weight is 4,096 × 8,192.

For up to eight columns, MXFP8 uses a register-decoding GEMV with F32
activations. Wider requests bypass the optimized dense-Q8 MMB path. Before the
fix, they decoded the weight to a temporary BF16 matrix, rounded activations to
BF16, and called hipBLAS GEMM with F32 accumulation/output. There is no retained
decoded weight cache. On gfx1151 the BF16 branch is enabled; the ordinary path
does not fall back to F32 SGEMM.

Measurements isolate the slow path to the BLAS output representation. With
identical decoded official BF16 weights, BF16 inputs and F32 accumulation,
Query B at 8,192 tokens took 231.25 ms for F32 output and 27.78 ms for BF16
output. Shared gate took 82.18 versus 8.48 ms, and shared down 74.50 versus
7.83 ms. These direct-BLAS times exclude packing, decoding and final casting.
They demonstrate that repeated weight decoding alone cannot explain the gap.

## Implemented result staging

On RDNA3.5, wide MXFP8 projections with default precision now write a temporary
BF16 result and cast it back to the graph's F32 storage. Weight values remain
exactly decoded, inputs are still BF16, and accumulation remains F32. The
result gains an explicit BF16 rounding boundary, matching ordinary BF16 matrix
multiplication. Explicit F32 precision and the one-to-eight-column decode path
retain their prior arithmetic. A compact-leading-dimension guard keeps padded
destinations on the prior path. All temporary storage uses the existing backend
pool and workspace admission; there are no persistent decoded weight copies.

The result buffer adds transient scratch: Query B at 8,192 tokens can require
512 MiB. Full-model memory admission and quality therefore need integration
checks alongside the speed measurement.

| Official layer-zero matrix | Tokens | Prior native MXFP8 | Patched native MXFP8 | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Query B | 8,192 | 256.83 ms | 37.54 ms | 6.84× |
| Output B | 8,192 | 300.61 ms | 35.70 ms | 8.42× |
| Shared gate | 8,192 | 82.95 ms | 10.42 ms | 7.96× |
| Shared down | 8,192 | 75.84 ms | 9.55 ms | 7.94× |

These end-to-end component times include the native graph's decoding, packing
and result cast. Each uses two warmups and three timed executions. Inputs are
synthetic BF16-rounded activations; weights come from the official prepared
artifact. Grouped Output A also completed at 513 columns in 2.86 ms. Sampled
patched outputs matched the decoded-BF16 graph exactly. Relative to the prior
F32-output result, sampled BF16 rounding error had NMSE about `2.8e-6`; this is
not full-model quality evidence.

The independent synthetic output fixture covers widths 1, 8, 9, 33 and 513,
one/three groups, gapped activation strides, odd 97-row output matrices, output
canaries, default precision and explicit F32 precision. An independent decoded
F64-dot oracle checks the intended rounding boundary. Existing Engram native
MXFP8 projection/apply tests also pass because their explicit F32 precision is
preserved. Engram and explicit-F32 indexer projections are outside this fix.

Raw local evidence is in `/tmp/ds41-native-dense-*.jsonl`, especially
`/tmp/ds41-native-dense-raw-attn_q_b.jsonl`,
`/tmp/ds41-native-dense-patched-attn_q_b-8192.jsonl`, and the corresponding
shared-expert and Output B files. Correctness logs are
`/tmp/ds41-output-fixture.log` and `/tmp/ds41-output-engram-regression.log`.
Full-model throughput and quality after this patch remain to be measured.

The official artifact also restores BF16 router weights, normalization vectors,
embeddings and the vocabulary output matrix. The latter is 5,120 × 129,280:
its BF16 weight occupies about twice the bytes of the old Q8_0 head. The router
uses BF16 rather than the old F32 matrix. HC function weights retain official
F32 values instead of the bootstrap F16 values. These are arithmetic changes,
so the prior throughput numbers are not precision-matched results.

## Explicit component probe

`ds41-dense-precision-probe` reads only the selected native MXFP8 matrix from an
existing GGUF file. It compares ordinary GGML dispatch for native MXFP8, its
exact decoded BF16 weights, a diagnostic F16 copy and a diagnostic Q8_0 copy.
It also isolates BF16-input/F32-accumulation BLAS calls with F32 versus BF16
output. It times repeated graph execution after two warmups and reports sampled output
NMSE/max error against native MXFP8. Allocation and offline encoding are outside
the timing. BF16 weights are exact; the BF16 GGML GEMM rounds its output before casting
back to F32, as does the new native MXFP8 default-precision path.
F16/Q8 results are diagnostic alternatives, not permission to replace official
representations or evidence of model quality.

Build the explicit target in a GPU-enabled build. Run it only with the shared
GPU lock while the model server is stopped. For example, after setting
`MODEL` to the official prepared artifact:

```sh
flock ~/.cache/ds41-gpu.lock build/server/ds41-dense-precision-probe \
  "$MODEL" blk.0.attn_q_b.weight 512 3
flock ~/.cache/ds41-gpu.lock build/server/ds41-dense-precision-probe \
  "$MODEL" blk.0.attn_output_b.weight 8192 3
flock ~/.cache/ds41-gpu.lock build/server/ds41-dense-precision-probe \
  "$MODEL" blk.0.attn_output_a.weight 512 3 8
```

Use the same normal executor environment for each comparison. A bounded first
matrix is Query A at 512 tokens; then Query B and Output B at 512/8,192 tokens.
The grouped probe supplies contiguous activation groups, so it does not include
all layout work of the actual attention-output graph. The sample covers all
output rows at the first, middle and final token of each group; it is not a
full-output or model-quality evaluation. This executable is not an automatic
CTest; its measurements above were run explicitly under the shared GPU lock.

## Bounded grouped activation packing

The first integrated 64K run after result staging failed before the BF16 GEMM.
The native backtrace and disassembly identify the outer dispatcher's full
noncontiguous F32 activation pack. Grouped Output A permutes its activations to
`[4096, 8192, 8]`; packing all eight matrices required 1 GiB before any inner
projection could run.

Local nonsplit MXFP8 dispatch now reuses one matrix's packed activation storage
across its existing serial channel/sample loop. This reduces that pack to
128 MiB. Weight broadcasting, input strides, output offsets, BLAS call count,
arithmetic and stream ordering remain unchanged. The BF16 result staging still
uses temporary storage; this packing fix does not claim to bound every pool
allocation or replace the engine's memory-admission policy.

A real operator regression limits the GGML physical pool to 4 MiB. The previous
three-group pack alone would need 6,319,104 bytes and is rejected by that budget.
The new operator completes at a measured peak of 3,792,896 bytes. It checks
actual token/group permutation, inter-group padding and weight broadcasting
against an independent decoded oracle, with output canaries and full refund on
retirement. Graph buffers and opaque BLAS allocations are separate component
domains in this test. The existing narrow/default/explicit-F32 output matrix
also passes. Evidence: `/tmp/ds41-matrix-pack-fixture.log`.

### Engram projection result rounding

The three Engram projection construction sites now share a precision policy:
native MXFP8 products use the backend default; every other weight codec retains
an explicit F32 request. This preserves the legacy F16 accumulation safeguard.
The native wide path still uses BF16 operands and F32 accumulation, with BF16
result rounding before F32 graph storage. Widths 1–8 retain their existing GEMV
arithmetic. No KV state or persistent weight representation changes.

The model-free full Engram fixture independently decodes the weights, computes
a F32 projection, and rounds that projection through BF16 before the complete
nonlinear Engram update. It also compares projection and complete update against
the previous F32-output reference. Widths 1, 8, 9, 32 and 513 pass. Rounded-oracle
projection NMSE is at most 5.27e-9 and complete-update NMSE at most 2.06e-13;
the tiny nonzero projection difference is a BF16 tie affected by accumulation
order. Against the old F32 result, projection NMSE is at most 2.99e-6 and
complete-update NMSE at most 1.14e-8; maximum update error is 0.000755 against
reference peak 0.744. The fixture separately enforces the tight rounded oracle
and a 1e-5 NMSE / 1% peak error budget against the old F32 reference.

Evidence: `/tmp/ds41-engram-rounded.log`. These are component numerical checks;
full-model quality and the expected Engram phase speedup still require the next
actual model run.

### Learned compact payloads reach native FFN kernels

`ds41-gpu-candidate-native-oracle` checks production importance-weighted encoders
against an independent CPU decoded weighted FFN. Synthetic native FP4 weights
are encoded as IQ2_XXS gate/up and Q2_K down, first with uniform importance and
then a nonuniform second-moment distribution. Both generations pass through
owned registry publication, including version checks and deferred copy-event
pumping. The same graph must observe changed output after replacement.

The fixture exercises three experts, route weights, a zero-weight duplicate
route and shared output. Width 1 uses the adaptive decode operator; widths 17
and 129 use the real bulk operator across its small/large routed tile boundary.
The CPU reference explicitly applies the decode Q8_1 F16 block-scale rounding,
or bulk BF16 weight/activation/hidden boundaries. Decode Q2_K uses an additional
F16 unquantized-sum correction; the decoded-vector CPU approximation is screened
numerically rather than claimed bit-identical. Every case must satisfy NMSE
below 1e-5 and maximum error below 1% of reference peak.

All six cases passed on gfx1151. Decode NMSE was at most 3.41e-7; bulk NMSE at
most 8.68e-9. Maximum absolute error was 3.10e-5 against peak 0.0430. Evidence:
`/tmp/ds41-candidate-native-oracle.log`. This validates quantizer payload layout,
scale handling, registry replacement and kernel arithmetic together. It does
not establish quantization fidelity against the unquantized whole model or
approve an individual live candidate's quality.
