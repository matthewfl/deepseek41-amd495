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
