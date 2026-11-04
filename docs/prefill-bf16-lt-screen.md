# Dense prefill BF16 library screen

Private standalone benchmark source; initially uncompiled/unexecuted while the
parent's actual server control owns GPU/CPU resources. No production dispatch,
precision policy, memory admission or default changes.

Current dominant MXFP8 prefill projections already use matrix cores: q>8 routes
through exact MXFP8-to-BF16 weights, rounded BF16 activations, rocBLAS GemmEx,
F32 accumulation and BF16 output restored to F32 graph storage. The old4096-row
trace contains MI16x16x16 Tensile kernels, not a scalar fallback. The existing
`f16-lt.cuh` helper requires native F16/F16/F32 with explicit F32 precision;
it cannot select these actual BF16-input/BF16-output products.

The benchmark in `bench/prefill_bf16_lt.cu` compares hipBLAS/rocBLAS against
hipBLASLt with exactly those same data/accumulator/result types. It calls the
actual exported production MXFP8/F32→BF16 and BF16→F32 conversion functions.
Random F32 weights are first quantized by the actual CPU MXFP8 quantizer.
Output-A uses eight separate weight groups and token-major strided inputs,
including the existing per-group2D F32 pack in the whole-operation timings.
This does not test a new direct-strided producer or batched-group algorithm.

Shapes (M output rows, N query rows, K inner width):

| Role | M | K | Groups | N |
|---|---:|---:|---:|---|
| q_b |32768|1280|1|512,2048,4096|
| output_b |5120|8192|1|512,2048,4096|
| output_a |1024|4096|8|512,2048,4096|

All explicit allocations, descriptors and candidate selection occur outside
timing. Sixteen Lt heuristic candidates are screened using three event-timed
repetitions. Four final alternating-order passes report medians for GEMM-only
and whole pack/conversion/GEMM/result-restore GPU intervals. Each measured
path receives identical data conversions. Vendor-internal allocation is not
instrumented; the output claims only zero explicit benchmark allocations.
The256MiB heuristic workspace cap is an isolated diagnostic constraint and is
reported with the chosen request; it is not a serving admission.

Numerical output includes full NMSE/maxabs/differing elements versus the
ordinary path, plus16 FP64 dot samples per group using the exact converted
BF16 operands. These report arithmetic changes rather than assuming bitwise
identity or asserting text quality. Random-data agreement cannot authorize a
production algorithm. `UNSUPPORTED` with return3 identifies no available Lt
algorithm instead of silently choosing a different type/precision.

Build-only, after parent resource release:

```
python3 bench/run_prefill_bf16_lt.py \
 --build /home/llm-server/ds41-adaptive-runtime/build/server \
 --output /tmp/ds41-prefill-lt
```

The runner uses a matching existing HIP compile command and snapshots the two
needed ggml libraries into the private output directory. `--run --role q_b
--rows 512` additionally requests one bounded GPU case with the shared
nonblocking flock and90-second timeout. It never waits in the GPU queue.
Without `--run` it performs no GPU initialization/execution. Test the nine
cases individually, not while a full serving process owns GPU resources.

Old real4096 trace dense38.184s contains weight dequantization1.456s,
activation conversion2.734s and result restore1.887s (global conversion kernel
counts span ancillary operations too). Removing conversion alone is not a
proven2x dense gain. Larger512/2048/4096 shape-selected Lt algorithms are the
specific major-library hypothesis being screened; no performance result exists
until the bounded cases execute. A2x improvement of an older25.7% whole-prefill
dense share would yield only1.147x whole-prefill under that share assumption.
