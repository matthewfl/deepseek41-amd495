# Dense Q8 source and vendor reuse gate

The actual64K profile's dense Q8 costs are material, but existing vendor
replacements do not show a useful win. No engine change or full model rerun is
justified by these gates. Storage remains Q8_0; no checkpoint was converted.

Actual recurring full8192-query-band geometry is reconstructed from GGUF tensor
headers, graph views and recorded kernel launch grids:

| Projection | K | M | Groups | Actual dominant GPU time / calls |
|---|---:|---:|---:|---:|
|attention output B|8192|5120|1|Q8MMQ7.387s/161, median43.631ms|
|attention output A|4096|1024|8|Q8MMQ5.272s/161, median31.541ms|
|query B|1280|32768|1|Q8→F16MMB5.686s/161, median34.222ms|
|shared gate/up|5120|2304|1each|Q8→F16MMB2.802s/322|
|shared down|2304|5120|1|Q8→F16MMB1.501s/162|
|query A|5120|1280|1|Q8→F16MMB.654s/162|
|KV|5120|512|1|Q8→F16MMB.429s/168|

These common geometries do not account for all shorter tails. The current output
B graph uses `ggml_mul_mat_grouped_src`: its group-major source is consumed by
MMQ's activation quantizer without materializing a contiguous matrix. Output A
reshapes weights to3D and permutes attention activations from `[4096,8,N]` to
`[4096,N,8]`. MMB only accepts contiguous2D weights, so this batched operation
uses MMQ. Query B already uses the Gufo-derived Q8→F16 WMMA kernel. Source:
`build_mla_output_projection` in deepseek4_graph.cpp, `ggml_cuda_mmb_supported_mm`
and `mmb_q8f16_launch` in ggml-cuda/mmb.cu and mmb-q8f16.cuh.

## Avoid repeating the prior dense F16-LT negatives

The existing laboratory records already test all recurring dense matrix shapes:
`/home/llm-server/llm-lab/records/ds41-64k/dense-shapes-lt/`, source
`experiments/ds41-1017/probe_dense_shapes_lt.cpp`, prior buildf2c8987.
Examples at8192queries:

- Output B: default Q8 39.79ms, prestaged F16-LT54.59ms,
  per-call dequant+F16-LT74.86ms.
- Query B: default Q8 39.48ms, prestaged F16-LT43.73ms,
  per-call66.45ms.
- Shared gate/up: default11.93ms, prestaged15.53ms, per-call22.60ms.
- Actual grouped-source output B in `grouped-output-lt2-n8192.log`:
  groupedMMQ47.00ms, contiguousWMMA44.16ms, contiguous dequant F16-LT76.70ms.

The prior F16-LT implementation measured all supported heuristic candidates and
selected candidate4. It was not an untested arbitrary candidate. It preserves
F32 accumulation/output. These do not prove every imaginable vendor algorithm
is slow, but repeating that same adapter is not justified.

## Newly tested distinct question: output A, eight independent groups

The historical dense fixture treated output A as one flattenedM8192 weight.
The real graph has eight independentM1024 groups and a permuted activation
layout. `experiments/check_output_a_vendor.cpp` reuses existing ggml operators
and existing GPU kernels to compare that exact geometry, N8192,K4096,M1024,G8.
Synthetic deterministic distinct weights and activations are quantized to Q8_0;
the CPU reference decodes the actual Q8 weights. All modes use the same stored
weights and actual group/token addressing.

| Complete operator | Mean of5 runs, ms | Sampled CPU-reference NMSE |
|---|---:|---:|
|Q8 MMQ + activation quantization|43.061|6.81e-5|
|Prestaged F16 weights + activation cast/gather + batched vendor GEMM|205.538|8.28e-8|
|Per-call Q8 dequant→F16 + same vendor path|217.048|8.28e-8|
|Prestaged BF16 weights + activation cast/gather + batched vendor GEMM|230.998|5.70e-6|
|Per-call Q8 dequant→BF16 + same vendor path|251.805|5.70e-6|

Two warmups precede5timed runs; full output is checked finite and128 sampled
(group,row,token) points compared against CPU dequantized-weight×original-input
sums. Both vendor types explicitly request F32 accumulation and F32 output.
BF16 has its expected extra input/weight rounding; this is not quality approval.
The baseline operator includes quantization and is therefore longer than its
31.54ms MMQ kernel alone in the full-model trace. No matrix-only result is
compared as though it were the complete operator.

The3D ggml vendor path calls rocBLAS batched GEMM, not the hipBLASLt GroupedGemm
interface. It can handle the actual view or its cast/gather via existing graph
ops, but the tested path is over4×slower even with weights already expanded.
No kernel optimization, expanded-weight cache or model integration follows.
This narrow result leaves a future direct hipBLASLt strided-batch implementation
unmeasured; it is not a reason to build that integration without a faster floor.

A layer-scoped expanded cache for output A(64MiB),output B(80MiB),query B(80MiB)
would be224MiB, retained across up to8full bands then released before layer
change. This avoids a~9GiB whole-model shadow, but the negative prestaged timings
already remove its performance motivation. Dequant scratch, layout conversions,
leases/events and host reserve would all need explicit admission; no baseline
memory credit would be assumed while Q8 storage remains resident.

Evidence `records/output-a-vendor-8192.log` records normal GDB exit0; shared GPU
flock held for the bounded fixture, released before notifying the engine owner.
No full model loaded, no model weights read, no quality or TPS claim. Source and
binary/library hashes are retained in `records/output-a-vendor-provenance.json`.
