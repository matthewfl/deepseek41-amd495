Focused streaming-attention resource probe
=========================================

Build (CPU only; configured build must already contain ggml libraries):

    python3 tools/build_stream_wmma_probe.py --build-dir /path/to/build/fast-server --save-temps
    /tmp/ds41-stream-wmma-probe --plan

GPU execution requires the manager's exclusive GPU window. A single case:

    /tmp/ds41-stream-wmma-probe --queries 4096 --history 16384 --blocks 3 --repeats 1

Without filters it runs six cases: 4096/8192 queries by 16384/65536/131072
history, 64 heads, dimension 512, compression ratio four, 512 indexed
compressed rows plus 128 chronological raw rows per query. Page mappings are
shuffled, selections vary by query, query/input values are deterministic.
The exact production `fattn.cu` kernel is included, not copied. Two launch
geometries are compared: head_groups/waves = 2/16 and 1/8, maskless indexed,
no splits, no inverse/forward RoPE. The canonical cached keys/query boundary
is F16 with F32 softmax/accumulation/output. This isolates that kernel; it does
not measure staging, index selection, RoPE, graph dispatch or end-to-end TPS.

Before timings, both variants are compared at three query positions
(first/middle/last), three heads and every output dimension. The reference is
an independent scalar FP64 dot/softmax/value calculation with the same F16
Q/K boundary and sink. These are **sampled** NMSE checks, not a whole-output
or whole-model quality qualification. Existing attention topology/future-row
isolation tests remain required before any production dispatch change.

Each candidate receives three ABBA timing rounds against baseline 2/16,
with one warm launch before each measured group. Defaults are three blocks
and one measured launch per group; --blocks/--repeats accept 1..10. Timings are HIP
events on the default stream. Query/output allocation is about 2 GiB at the
largest case plus compressed/raw caches and index buffers; temporary host
initialization can consume another ~1 GiB. This is a warm repeated-layer
microbenchmark and does not establish cold-cache or full-model speedup.

Candidate 2/8 was rejected at compile time: private segment 132 bytes,
192 next-free VGPR, versus private segment zero for both retained variants.
Standalone baseline metadata: LDS 33792 bytes, VGPR count 162;
1/8: LDS 25408 bytes, VGPR count 143. The earlier live profile reported
168 VGPR for baseline; standalone compiler context/resource counts are not
a substitute for runtime occupancy or a measured scheduling improvement. No precision/default/admission setting is changed.
