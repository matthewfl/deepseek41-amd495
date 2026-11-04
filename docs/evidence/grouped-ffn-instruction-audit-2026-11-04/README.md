# Grouped q8–q12 FFN: instruction and prepack audit

CPU/source-only follow-up to0195446 while V7 is frozen/live. No GPU execution,
implementation, build or new performance measurement. ShapesD5120/H2304/E384,
six routes/query. Current E384 stable24x3 q12 pipeline is3.038800ms/layer;
40-layer extrapolation121.552ms is not a whole-model profile.

## What source establishes

`ds41_grouped_ffn.cuh::dot<C>` already decodes each IQ2 weight once for its
static2/3 query accumulators. A32-weight chunk loads its packed64bit code,
performs four grid lookups (2KiB table), sign expansion/popcount, negation and
permutation, then eightDP4As/query, integer odd-scale multiplication/division
and F32 activation/weight rescaling. Decoded signed bytes are±8,±25,±43.

`down<C>` shares four output rows' Q8 operand loads and activation sums, then
performs Q2 unpacking, scale selection, DP4A and separate floating sd/sm work
for each query/output row. Prior fixed3 binary metadata reported GU91VGPR and
down106 versus baseline GU77/down45, allzero spills. These are prior metadata,
not a new occupancy measurement of the current serving binary.

At72routes, useful GU integer dots require424.673million lane-levelDP4As,
down212.337million, plus53.084million DP4As for activation subblock sums.
These source-operation counts are not issued-wave instruction counts or cycles.
Compiler hoisting/CSE, load widths, cache, dependency chains and occupancy must
be measured before declaring codec or activation loads dominant.

The Q8 input/hidden buffers are only414720/186624bytes; expandedF32input1.475MB,
hiddenF32.664MB, routeoutputF321.475MB. Small stored buffers do not imply cheap
consumption: GU reloads operands for every hidden row and projection. Counting
lane-request operand bytes gives roughly1.8–1.91GB/layer in GU (half versus
32bit scale loads), and.319–.425GB in down. Down's code operands alone are
212.337MB; repeated scale operands add106.168–212.337MB. These include duplicate
requests and are NOT DRAM traffic; wave broadcasts/coalescing and cache hits
can reduce physical bytes enormously. Do not add them to the DRAM roofline.

An earlier actual24x3 component fixture measured inputQ8quantization.017320ms
and hiddenquantization.018000ms. Eliminating both would save only~1.41ms across
40layers. That earlier pipeline's GU2.092480/down1.707320ms are pre-grouped
values; they do not establish the current grouped stage fractions. Metadata,
copies and quantization alone are not a plausible50ms improvement.

## Exact IQ2 prepacking: signed-byte cache is not a2x path

Exact signed-byte prepack must retain each32-weight odd scale and the canonical
integer division boundary `sum*odd/8` before F32 rescaling. It cannot simply be
converted to ordinary Q8_0/hipBLASLt weights: absorbing scales into FP16/BF16
weights or changing the division placement changes arithmetic. A practical
8byte header plus256signedbytes gives264bytes/block instead of66bytes.

| GU layout | GU bytes/expert | extra for24hot experts×40layers | complete24expert payload/layer | payload floor at200GB/s |
|---|---:|---:|---:|---:|
|canonical66B blocks|6082560|0|238878720|1.194ms|
|signedbyte264B blocks|24330240|17.518GB|676823040|3.384ms|
|hypothetical nibble136B blocks|12533760|6.193GB|393707520|1.969ms|
|hypothetical3bit104B blocks|9584640|3.362GB|322928640|1.615ms|

All include unchanged canonical Q2down. Nibble/3bit are capacity illustrations,
not existing implemented formats or predicted timings. Native FP4 and IQ4_NL
codebooks do not exactly represent all±8/25/43 values with their standard
scaling; substituting a custom LUT requires a new format/loader.

The signedbyte payload floor already exceeds today's3.039ms whole pipeline.
Even at nominal273.056GB/s it is2.479ms, at most1.23x before any arithmetic.
A per-layer temporary prepack avoids17.5GB retention but reads146MB canonical
GU, writes584MB expandedGU, then reads584MB expandedGU plus93MB down:
~1.408GB/layer, before other traffic. This is worse. Persistent caching would
need a newly admitted immutable owner, version invalidation and17.5GB extra
for the stable960expert-layer hot set. No existing allocation receipt proves
that capacity. A small cache covering a small fraction of960versions cannot
credibly produce a whole-model2x FFN gain.

## Existing alternatives and bounded next action

- Existing integerMMQ16 was already tested on actual24experts×3routes:
  6.195960ms versus oldwide4.243920ms; GU1.265080+1.297880ms, down3.630800ms.
  It is now further behind grouped3.038800ms. Native16-column WMMA pads three
  useful columns by5.33x; metadata/quantization were small. Repeating the same
  library call is not a new candidate. `mmb-w8a8.cuh` also has16-column minimum
  tiles and expects Q8_0 scales; it is not a drop-in exact IQ2/Q2 replacement.
- Prior Gufo qwarp8/shared-LUT row grouping and scalar fused-GU screens regressed
  atq4. Shared LUT placement, removing small quantization kernels, or another
  schedule sweep has no demonstrated major opportunity.
- No existing rocBLAS/hipBLASLt entrypoint consumes this canonical codec and
  preserves Q8_1 block scales, IQ2 integer division, and Q2 affine-min arithmetic.
  Dense expansion changes the traffic budget; ordinary matrix-core peaks do
  not prove a small-three-column speedup.

First bounded action after V7 releases GPU: time current groupedGU, down,
fallback/native and quantization separately on the existing E384q8/q12 roster,
then inspect load/VALU/occupancy counters for the dominant stage. Keep complete
pipeline time as the acceptance metric; separate components need not sum exactly.

If GU operand-load/instruction pressure is a large fraction, one materially
different candidate is a fixed two-output-row,32lane groupedGU microtile using
the existing Q2-four-row kernel's operand-hoisting pattern: explicitly load
each Q8 activation chunk once for gate/up and both output rows, retaining the
current per-row reduction order. This is distinct from the rejected Gufo
8lane/serial-row loop. It could reduce activation-load instructions up to4x;
weight decoding and useful DP4As remain. Registers/occupancy may negate it.
If GU is half the pipeline and this stage doubles, wholeFFN improves1.33x
(~30ms/40layers), a conditional motivation rather than a claimed gain.
Approve only that bounded candidate if the component profile supports it;
otherwise there is no source-grounded existing-library2x path to recommend.
Do not implement a prepack cache or repeat MMQ16 without a different cost model.

## Anchors

- ggml-cuda/ds41-mixed-kernels/native/ds41_grouped_ffn.cuh:33–90,112–129.
- ggml-cuda/vecdotq.cuh:1360–1456: signed levels, block scale and exactdivision.
- ggml-cuda/mmb-w8a8.cuh: Q8_0 integerWMMA tile/layout contract.
- tests/runtime/gufo_iq2_rowgroup_prototype.cuh: rejected serial4row/qwarp8 loop.
- docs/evidence/triple-expert-mmq16-2026-11-04/: actual24x3 components/oracle.
- docs/evidence/grouped-ffn-backend-2026-11-04/: current E384 full pipeline.
- docs/evidence/four-stream-ffn-2026-11-04/: prior Gufo/scalar rejection scope.
