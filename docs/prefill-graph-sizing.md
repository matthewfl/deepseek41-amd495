# Cold-prefill graph sizing

`deepseek4_size_prefill_layer` defines the same single-layer phases used by
`deepseek4_step_layer_range`, without allocating checkpoint/cache payloads or
running a backend. Its supported scope is the normal adaptive, staggered-HC,
dense-flash layer-major band, with 6–8192 rows. Cluster execution and missing
adaptive or native HC descriptors are rejected. Images, hybrid experts and
pipeline overlap are outside this interface.

The caller supplies actual weight codecs, the buffer type, resolved backend
capabilities, layer/position/row interval, selection-store interval and hash
routing availability. Cache descriptors must represent the **pre-band** raw
history floor and committed compressed/indexer row counts. Cropped late-layer
bands therefore retain their real absolute positions rather than being sized
as new prompts. Backend class identity is explicit: disabling a segmented-KV
policy does not turn a HIP backend into another backend.

Production and sizing share the attention, FFN, HC and Engram graph definitions.
KV/compressor writes, index-selection publication and capture completion remain
explicit graph roots. A KV-only interval prunes query-output/FFN work in the
same place as production. Model, cache, adaptive pointer/format/journal tables,
selection store and residual transport are external allocation roots, not free
memory or part of a new inference graph arena.

Each result reports arena bytes, metadata capacity/usage and node count for
attention, FFN, HC pre, HC post and Engram. The normal shared-arena policy uses
the **maximum** attention/FFN arena, not their sum. HC pre/post and Engram retain
separate owners. Small tails that retain per-layer FFN arenas are identified
separately. Borrowed HC input and in-place/borrowed residual choices follow the
same production shape, backend and environment checks.

Attention host input staging is also reported. Sizing omits large causal-mask
value vectors while retaining their exact tensor topology; the common vector
length calculation accounts their real production payload bytes. Other integer
and float input bindings are counted from their production lengths. This staging
owner exists alongside the graph arena during execution. Engram reports its
chunk's key-input payload; asynchronous source-read windows and whole-band key
storage remain the caller's separate owners.

These results are **not a complete memory-bank capacity**. Persistent weights,
expert tiers, KV pools, residual transport, feature tails, journals, cache
retention, asynchronous I/O and backend/kernel scratch need their own lifetime
and accounting plans. Serialized phases must not be summed as simultaneous
owners merely because they appear in one result.

`ds41-prefill-metadata-sizing` checks payload-free construction, cropped
selection offsets, compression/history boundaries, 6/129/8192-row bands,
Engram, KV-only pruning and HIP HC borrowing policies. For small cases it also
constructs production graphs with real external CPU buffers and populated host
bindings, then compares ordinary gallocr allocation with the metadata estimate
for all five phases. It executes no inference and does not claim full-model
throughput or whole-bank admission qualification.

The same executable has a separate allocation-only HIP qualification mode,
`DS41_PREFILL_SIZING_HIP=1`, registered as
`ds41-gpu-prefill-metadata-sizing`. It uses the real HIP buffer type and real
external model/cache/residual buffers, including borrowed HC pre/post inputs.
It performs no graph compute. Small cases allocate all five phases; the maximum
8192-row ratio-128 case allocates attention, FFN and both HC phases. The other
8192-row ratio-1/ratio-2 cases remain metadata-only, explicitly printed as
`physical=0`; this avoids repeating multi-GiB allocation tests unnecessarily.
Engram's real allocation comparisons use 129-row chunks, not the maximum chunk.

Both modes passed under GDB with the normal AMD executor defaults (CPU 1.15s,
HIP 1.12s). The HIP maximum attention arena was 2,390,951,680 bytes; ordinary
allocation matched the metadata estimate, and the allocated HC/FFN phases also
matched independently. Evidence is in
`~/.cache/ds41-runs/prefill-sizing/{cpu-gdb.log,hip-gdb.log,results.json,provenance.json}`.
This proves phase allocation/topology, not a complete bank or full-model run.

## Concrete stager owner plans

`deepseek4_size_prefill_owners` walks a **concrete** prefix, optional checkpoint
and decoder-presence schedule using the actual stager chunk policy and causal
cone. Every interval retains its original absolute position and selection
column offset. Compressor counters advance through the same helper used after
production layer execution. This is not an all-request/context envelope.

The physical stager and planner now share chunk transport tensor definitions
and pinned embedding/HC/journal layout. The plan includes contiguous cache,
initial maximum-context selection store, copied prompt tokens, optional feature
owners, chunk residual/input/journal buffers, whole-band Engram keys, the real
64-token reader scratch layout and configured reader stack plus default guard.
HC CPU/device mirrors are separately identified shared model owners; per-cache
hash tables are separate host owners. Metadata-pool control objects and global
runtime/driver/thread-cache owners remain external rather than receiving an
invented per-stager payload allowance.

Phase peaks are exact gallocr results for their individual topologies. Aggregate
owner-class maxima are conservatively summed: shared attention/FFN uses a max,
HC and Engram keep separate owners, and per-layer small-tail FFN graphs are
summed. The initial large selection-store allowance remains in later chunks'
aggregate even when chunk retirement recreates a smaller store. This is a bound
on named owners, not an executed high-water measurement. A second deliberately
loose bound sums all aligned non-view, non-external temporary tensor allocation
sizes for each defined topology. Neither bound claims coverage of unenumerated
prefix, checkpoint, compressor-phase or chunk-policy classes.

Stager begin fences and retires reproducible peer graph arenas. Other streams'
request/draft/KV/feature owners and graphs rebuilt between yielded layers still
coexist; the final capacity solver must add their separately derived plans.
Cancelled asynchronous reads retain their payload tickets and prevent another
stager from admission until retired, so the planner does not assume two stagers
can overlap. Attention host value vectors are currently pageable and explicitly
identified as such; accounting them does not claim that they have been pinned.

The official-header 65536-row schedule at context 73728, with normal defaults,
produced eight chunks and 187 executed intervals in 0.13s using CPU sizing.
Named stager bounds were 8,582,646,112 bytes native, 1,091,745,792 bytes host and
331,550,720 bytes metadata; shared HC owners were separately 157,286,400 bytes
native and 157,941,760 bytes host. The all-temporary native bound was
14,177,533,792 bytes. These exclude active target/MTP overlap and backend kernel
scratch. Evidence: `~/.cache/ds41-runs/workspace-sizing/prefill-owner-official.log`.

### Bounded cold-prefill families

`deepseek4_size_prefill_owner_envelope` reports an execution-owner envelope,
separately from the concrete schedule report. It currently accepts chronological
text-only adaptive prefill with 128-row SWA, shared compressed/index selections,
512 selected rows, compressor ratios 0/1/2, the normal F16 prefill transport
policy, a maximum chunk of 2,048, 3,072 or 4,096 rows, and context capacities
from that chunk ceiling to 73,728.
Other profiles are rejected. This function does not select a chunk ceiling or
change the running engine.

The persistent cache and selection owners use the real context capacity. Phase
construction instead uses a payload-free cache descriptor with capacity
`context + chunk + 2`. A maximal history can therefore coexist with a maximal
query width, even when that combination cannot occur in an actual request.
Absolute positions and cropped raw-window floors remain explicit. No checkpoint
payload, graph arena, tensor upload, or inference is performed by this pass.

The finite family splits query widths at the production retention/HC/transport
boundaries: 6–8, 9–63, 64–128, and 129–`maximum_chunk_rows`. Both parity endpoints are defined
for every class. Within a class, aligned allocation sizes grow with query width:
projection, residual, selection, and HC shapes are products of fixed dimensions
and query rows; compressor output sizes are monotone floor/ceil counts with a
two-row period; padding rounds upward. The pass defines both raw-prior branches
(zero and 128), both compressor phases, and the indexer identity/scoring and
candidate-block branches. Threshold neighbors are placed relative to both query
start and query end, rather than assuming a single endpoint covers a mixed
identity/scoring prefix. It adds independently maximal identity and concatenated
selection tensors to the shared-phase bound, so that this competing-prefix
tradeoff cannot reduce the allowance.

Every graph uses the same production definition and sums all independently
aligned non-view/non-external tensors. These sums bound graph allocation without
assuming gallocr packing or liveness is monotone. The envelope keeps the largest
shared attention/large-FFN owner, every layer's small retained FFN, and independent
HC-pre, HC-post and Engram owners simultaneously. Each physical buffer class is
page-rounded. Host transport, whole-band Engram keys, source-read scratch, reader
stack/guard, feature owners and metadata are charged separately. Small-row host
attention staging is still pageable; sizing it does not make that payload pinned.

HIP kernel scratch is queried on each actual graph. Any unsupported branch or
unqualified persistent memo owner makes the result incomplete and prevents use as an
execution allowance. The result excludes shared model HC mirrors and active
paged KV, request, target, and MTP owners; the final admission policy must combine
those separately. It is not a complete bank-capacity estimate or a measured
performance guarantee.

The official-header fixture reports both concrete chunk ceilings
2,048/4,096/6,144/8,192 and compact envelopes for 2,048/3,072/4,096. CPU mode checks topology
and owner arithmetic but intentionally cannot qualify HIP scratch. Setting the
fixture-only `DS41_PREFILL_OWNERS_HIP=1` initializes the real backend for allocation
sizes and scratch queries without allocating checkpoint or graph payloads.

At the official 73,728-token header geometry, the concrete schedule reports were:

| Maximum chunk | Arena owner sum | All-temporary native bound | Host owners | Metadata |
| --- | ---: | ---: | ---: | ---: |
| 2,048 | 3.870 GB | 5.996 GB | 153.7 MB | 130.2 MB |
| 4,096 | 5.441 GB | 8.755 GB | 211.6 MB | 197.3 MB |
| 6,144 | 7.280 GB | 11.772 GB | 304.1 MB | 264.4 MB |
| 8,192 | 9.120 GB | 14.790 GB | 396.6 MB | 331.6 MB |

The complete finite-family candidate queries at that same context capacity are:

| Chunk ceiling | Native owners | Host owners | Metadata | HIP kernel scratch |
| --- | ---: | ---: | ---: | ---: |
| 2,048 | 6,148,976,640 B | 154,899,968 B | 196,440,640 B | 466,829,312 B |
| 3,072 | 7,834,722,304 B | 201,152,000 B | 229,995,072 B | 466,829,312 B |
| 4,096 | 9,537,245,184 B | 247,404,032 B | 263,549,504 B | 466,829,312 B |

Each candidate defines 16,320 topologies. CPU and HIP owner totals match, and
all HIP scratch queries are complete. Shared HC and other executors remain
separate; these rows are not whole-server memory or throughput results.
The smaller caps retain the same compressor-period and branch proof. The only
query-width endpoint changes are `cap - 1` and `cap`; physical page size and
fixed graph-metadata overhead constants remain unchanged.

These CPU allocation-size reports exclude kernel scratch and shared HC owners.
The stronger 4,096-row family (including retained tiny FFNs and the independent
identity/concat allowance) reports 9,537,245,184 native bytes, 247,404,032 host
bytes, and 263,549,504 metadata bytes with CPU allocation sizes. Those are owner
bounds, not TPS measurements; CPU scratch is explicitly incomplete. The final real-HIP metadata query covers all 16,320 family cases with complete
kernel scratch: 466,829,312 bytes, including no retained memo charge. Native,
host and metadata owner totals match the page-rounded CPU report above. Shared
HC remains separately reported (157,286,400 native, 157,941,760 host and 36,864
metadata bytes). No model was loaded or inference performed by that query.

The stager's owner-thread handoff retires optional gathered graph/upload caches
before admitting initial owners, before checkpoint-resume transport, and after
asynchronous Engram readiness before a resumed layer computes. An I/O-only yield
does not evict graphs. The graph-only helper fences actual borrowers, retains
the gathered runtime and immutable HC mirrors, and leaves canonical KV, slots,
compressor/Engram state and MTP features untouched. Repeated calls without graph
owners are no-ops without a fence. Active request/draft owners still coexist
with the stager and must be accounted separately.

The small actual two-slot engine oracle verifies physical/lease refunds,
idempotent eviction, unchanged KV/features/page ownership, and exact rebuilt
continuation. Its normal bulk-to-MTP fixture uses the same handoff callback.
This proves the owner transition, not full-model throughput under a smaller
chunk ceiling.
