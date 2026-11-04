# Current bulk FFN: four independent512 chunks vs packed2048

Goal:>=1600 aggregate fresh-prefill TPS across four128K streams, preserving
401408 configured capacity/four slots. This component fixture is not a serving
measurement and changes no production code or kernel geometry. Current public
GGML bulk operator, D5120/H2304/E384/R6; allcompact IQ2 gate/up,Q2down.

Independent perstream input, sharedoutput, IDs/routing allocations. Four512
operators compare with one2048 operator, including GPU packing of all four
input/ID/routing/shared matrices and scatter back into four distinct outputs.
Every expert has separately allocated payloads, different block scales/codes.
The same weights, nontrivial inputs, nonzero shared output and zero-route cases
serve both paths. Each query has six unique IDs, asserted before GPU execution.
No contiguous-input packing is free and no repeated FFN work is hidden.

|roster|sum perstream active / union|captured4x512 ms|packed2048 ms|speedup|
|---|---:|---:|---:|---:|
|uniform|1536/384|360.945587|110.257797|3.2737x|
|commonhot96,4hot+2cold routes/query|1536/384|414.637970|130.224518|3.1840x|
|disjoint96experts/stream|384/384|122.473953|125.432434|0.9764x|

All three cases: FULL2048x5120 output bitexact against four512 reference, NMSE0,
maxabs0, finite; captured replays retain exact outputs. Two warmups, seven
alternating eventtimed samples, discard first2, median remaining5. GPU event
time covers whole captured graph, not just GEMM. Captures52split/38packed nodes.
Setup, allocation, readback and uploads are outside timing. Library GGML graph
callbacks disabled; no production replay/cache/admission claim follows.

Initial invalid skew formula allowed duplicate experts within a query. The
first run stopped its correctness assertion; its log is explicitly excluded.
Corrected split/cold pools and added six-ID uniqueness assertion before the
accepted run. Initial uniform431.483→132.201ms (3.264x) shows absolute clock
drift; ratio agrees with accepted3.274x. No failed skew result is promoted.

## Allocation

Canonical compact weights3822059520B. Fixture tensorbuffer1191724928B includes
BOTH plans coexisting: split scratch4x101742736=406970944B, packed scratch
406952368B, inputs/outputs, routing, packing/scatter and graphowned storage.
GGML kernel pool planner is complete,0B for both graphs. HIPgraph/driver opaque
allocations are not claimed as measured peak. Input packing copies167968768B
logical payload, output scatter41943040B (read/write memory traffic may double
these, subject to cache). This is not a complete serving workspace proof.

GPU libraries were frozen after root paired build3959 terminated. GPUlibSHA
4a21b6a493615e24b4e14fd5bedb272d9feae4c069473d54b054886366ee6dd9.
Accepted run resolves all GGML dependencies including CPU library from private
snapshot via LD_LIBRARY_PATH. No main library was rebuilt/interposed.
Source checkpoints:fda9a86(initial),b5ebdf6(valid rosters),054d953(SDK support).

## Standalone selected-region SDK attribution

ROCm SDK7.14.0/rocprof1.3.2. Direct ROCTX resume/pause and markerpush/pop only;
NO GGML ROCTX callbacks. Exactly one captured split and packed execution per
roster, six selected regions; warmup, uploads and correctness excluded. All270
kernels map to exactly one region. Application6.37s, trace exited0, same full
output correctness. SDK timings are diagnostic, separate from headline medians.

|uniform kernel family|split4x512 ms|packed2048 ms|
|---|---:|---:|
|compact pairedGU|238.850|66.723|
|compact Q2down|167.852|44.647|
|input BF16/nativeFP8 preparation|1.013|0.712|
|grouping+descriptors|0.385|0.568|
|shared/route combine|3.268|3.089|
|input packing|0|1.489|
|output scatter|0|0.322|
|inactive native paths/mask|2.837|1.124|
|all kernel durations|414.206|118.673|
|marker wall|415.096|118.860|

Packed skew GU70.823/down47.343ms; disjoint GU70.202/down49.525ms.
GU+down are~94% in each packed case. Packing, quantization, grouping, combine
and inactive paths are not a2x opportunity. Kernel duration sums are from the
profiled run, not terms to add to unprofiled medians or serving walltime.

EXACT active uniform/disjoint templates:

- GU mmb_routed_glu_kernel<64,64,16,32,48,true>:176VGPR,27648B LDS,scratch0.
- down mmb_routed_kernel<128,64,32,32,42,false>:176VGPR,27648B LDS,Scratch_Size40.
- Skew also activates bigGU<128,128,32,64,48,true>:256VGPR,55296B LDS,scratch0;
  bigdown<128,128,32,64,42,false>:224VGPR,36864B LDS,Scratch_Size40.

The compile-time pairedBM128 macro changes BIG GU, not smallGU. VGPR/LDS and
private scratch are resource evidence, not proof occupancy/codec dominates;
exact spills/ISA/counters require separate qualification.

## Interpretation and next bounded candidate

Batching gains require expert overlap: sum(active_stream)/union(active) varies
1..4. Uniform/generalhot rosters benefit; disjoint96-pool negative control does
not. Same-stream512 temporal expert reuse differs from decode's3columncase.
Actual V7 occupancy is needed to predict serving benefit. At~20 fullFFN layers,
uniform packed110.258ms alone extrapolates to~929TPS, not1600; all other work
remains. Actual graph causalcone uses~20 full oldprefixFFNs, layer20 KV-only,
with bounded full-tail/MTP exceptions. Never apply40 fullFFN layers to oldprefix.

CurrentminimumBN64 stages8/16/32 useful rows perexpert for512/1024/2048uniform.
Tailjact skips inactive16column WMMA fragments, so8x/4x/2x column-slot padding
is NOT actual arithmetic padding. Four8column groups become one32columngroup:
weightpasses drop~4x; ideal fragment arithmetic drops~2x.

Next approved PRIVATE single geometry: smallGU/down BM128/BN32/WTM16/WTN32,
using existing MMB engine/codec; inspect register/LDS/scratch metadata BEFORE
GPU timing. At<=16 columns it spreads useful rows across all8waves instead of
4, halves B staging and changes down liveaccumulators. Counts33..64 may need
more weight tiles, so measure the same three rosters and full pipeline. No
2x gain is assumed, no broad tuning or production enablement is authorized.

Reproduction: bench/run_prefill_ffn_four_chunks.py --lib-dir MATCHING_GGML_SRC
--output-dir PRIVATE_DIR [--run] [--sdk SDK_ROOT]. Compile-only by default.
--run uses sharedflock+180s timeout; only run after root releases GPU reservation.
SDK mode adds --profile; missing SDK controls fail before allocations.
bench/analyze_prefill_ffn_four_chunks.py PROFILE_DIR --output SUMMARY.json
reproduces the complete six-region classification and rejects unclassified data.
