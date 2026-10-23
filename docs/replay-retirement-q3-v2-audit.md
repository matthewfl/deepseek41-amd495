# Replay retirement audit: normal q3 v2

CPU-only audit of the completed authoritative exact-indexer run `/home/llm-server/.cache/ds41-runs/decode17-normal-eager-replay-q3-v2/gdb.log`; no GPU/build or new performance experiment.

Exact log evidence:

- One `[cuda-admitted-arena] materialized_backing` line exists: line163, graph1,467173376bytes. No backing re-materialization occurs between warmup, cold64K and continuation.
- Native speculation summaries occur at lines188/759/796: warmup3rounds, cold58rounds and continuation32rounds. Their CLOCK_MONOTONIC intervals are335133661150384–335134150640172,335262337509084–335271466786759 and335272319841704–335277371468507ns respectively.
- The sole final replay summary at line809 follows all three requests: captures6, replays86, warmups23, evictions23, key_misses23, fallbacks0, scope_eligible115, last_eviction=arena_retired.

The final `arena_retired` reason is consistent with shutdown destruction after those requests, **not** evidence of physical arena churn each round. Materialization logging demonstrates that the physical arena was not repeatedly retired/recreated during these requests.

In `runtime/deps/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml_cuda_eager_replay_state::clear_entry` (~line850) increments evictions whenever the signature is occupied, including a warmup-only variant with no HIP executable. The count does not mean23captured executions were destroyed. The23key misses each receive an eager warmup; eviction totals can include ordinary two-slot LRU turnover, range invalidations and final destruction. Existing aggregate counters do not separate these causes or their phases. Six actual captures and86actual replay launches are distinct from those signature lifecycle counts.

Physical `ggml_cuda_pool_leg::release_arena` (~line904) fences live GPU readers, calls `retire_replay`, frees backing and changes generation. Clearing both entries here is required: both captured graphs may contain scratch pointers into that same physical backing. Preserving a graph merely because its model/expert lease is alive would leave stale scratch addresses.

There is a separate conservative opportunity: `ggml_backend_cuda_graph_invalidate_range` (~line7329, eager HIP branch) validates nonempty begin/size, synchronizes, then clears both entries without testing whether their metadata overlaps that range. Runtime callers include `ds4_retire_native_graphs` (~graph.cpp490), fused graph `invalidate_native_graphs` (~graph.cpp7242), and other graph destruction (~graph.cpp9945). Retiring unrelated metadata can therefore evict unrelated entries. Selective invalidation would need exact ownership/dependency coverage for every referenced tensor/view and captured buffer; a root cgraph pointer alone is insufficient. No material runtime loss is established by the q3v2 aggregate, so no implementation is proposed.

Expert promotions/demotions are not arena retirements. Per-call fresh resident leases protect current versions/table backing through synchronous completion, and mixed-format expert dispatch reads current codec/pointer tables on the GPU. Pinning ordinary process memory does not introduce a new replay invalidation path.

The next diagnostic should attribute actual CPU samples/kernel intervals first. CPU samples can reveal active waits, graph construction, signature work or launch overhead, but they do not by themselves prove GPU critical-path cost or durations additive with GPU time. Do not infer a large replay-churn optimization from23evictions alone.
