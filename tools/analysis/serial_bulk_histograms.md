Serial bulk histogram attribution
=================================

    python3 tools/analysis/serial_bulk_histograms.py /path/to/capture-dir --output analysis.json

Default dimensions are DS41 D5120/H2304. The histogram schema does not contain
weight dimensions; supply --dim/--intermediate when analyzing a synthetic
fixture (e.g.256/256). Dimensions must be multiples of256. Input is at most40
layer records,64KiB each, from the serial occupancy hook. Exact format totals,
expert counts and per-layer token counts are validated. Different rows per
layer after causal-cone clipping are expected and retained. Aggregation sums
invocation observations; it does not merge an expert's counts across layers.

The output includes exact n_e histograms, cold/hot buckets, useful route columns,
issued16-column fragment columns and their ratio per format. This is a *column
math* utilization measure, not occupancy, register utilization, achieved FLOPS
or a prediction of duration. Both mmb_tile_gemm and mmb_tile_gemm_glu set
jact[j] when a fragment's first column is below n_cols, and guard B-fragment
loads and WMMA instructions with it. Their routed/native callers use TAIL=true.
BN64/BN128 are multiples of16, hence summed valid fragment columns are exactly
sum_e(16*ceil(n_e/16)), regardless of which threshold is selected. Model M/K
are exact tile multiples for the admitted dimensions; no M/K padding is inferred.

For thresholds65/96/128, n_e>=threshold selects ceil(n_e/128) big descriptors;
otherwise n_e>0 selects ceil(n_e/64) small descriptors. BN staging columns are
reported separately. At65 routes, both policies stage128 columns and issue80
fragment columns, but threshold65 uses one big descriptor while96/128 use two
small descriptors. At48 routes, WMMA column math utilization is100%, even
though BN64 staging utilization is75%. Do not treat BN padding as WMMA waste.

Each nonempty descriptor decodes a full expert projection weight matrix across
M tiles, even for a short N tail. Logical payload-stream lower bounds multiply
descriptor count by the complete encoded expert payload: GU(two matrices) and
down(one matrix) separately. For D*H elements per matrix:

- IQ1_S uses50 bytes/256 elements for all three matrices.
- Compact IQ2_XXS uses66 bytes/256 for each GU matrix, Q2_K84/256 for down.
- Native FP4 uses one nibble/value plus one exponent byte/32 values.

These sizes follow ggml-common.h block layout assertions and the native loader.
They exclude page/allocator rounding, owner metadata, lookup tables, activation
traffic, input padding and duplicate scale reads within a decoder. Unique
selected payload totals are sums of *per-invocation* payloads, not globally
unique resident memory. A logical stream is not a physical DDR read: caches,
transaction coalescing, repeated decoder loads and codebooks require measured
counters. The bucket_streams table makes cold1..15 experts' full-matrix decode
burden visible alongside their issued fragment columns, without guessing time.

CPU tests cover1/15/16/17/64/65/127/128/129, threshold transitions, exact block
sizes, zero groups, clipped per-layer rows, aggregate conservation and malformed
metadata. No GPU execution, production dispatch or precision policy is involved.
