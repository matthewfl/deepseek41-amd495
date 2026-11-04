# Four-stream 128K decode performance work

The target is **at least 40 aggregate sustained decode tokens/s across four
active conversations**, each with at least **131,072 tokens of context**, while
keeping the server configured for **401,408 tokens per stream and four request
slots**. This is in progress; component improvements are not a passing serving
result. No clock, power-mode or target-precision change is part of this work.

The starting four-by-400K qualification measured 10.264 aggregate tokens/s with
MTP off. It is not a 128K baseline. [That report](context400k-four-streams.md)
remains the capacity evidence until the changed executor is rechecked.

## Initial findings

The old launcher applied its fast target flags only to the two-slot strict MTP
profile. Four-stream AR therefore omitted existing direct paged indexing, mapped
history buckets, shared page maps, static norm mirrors and resident replay.
These target execution choices are independent of whether draft proposals run.
The four-stream AR profile now selects them while keeping exact indexing and the
same target quantization/vocabulary policy.

A synthetic four-independent-slot test checks identical logits and persistent
KV/compressor state against the legacy path. Shared map entries fall by half for
the fixture's two matching layers; mapped buckets reduce eight changing graph
families to two over the stable interval. The 128K exact direct-paged indexer
screen is approximately 7–9 times faster than generic mapped scoring, with
bit-identical scores. These are component observations, not whole-server gains.
See [component evidence and limits](four-stream-graph-screen.md).

Replay requires both a resident-weight lease and an admitted scratch arena.
Enabling its environment flag alone does not create either. The new AR startup
plan authenticates prepared model metadata and sizes complete prefill/verifier
kernel scratch; it keeps the existing 16 GiB execution allowance and full
400K/four-stream geometry. Sparse execution-owner log snapshots record actual
captures, replays, guarded fallbacks and pool availability. A synthetic registry
without real resident weights must refuse replay rather than invent ownership.

The FFN investigation tests existing alternatives first. It uses random model-free
payloads and alternating HIP-event measurements with correctness comparisons,
so failed kernel ideas do not require loading a model or recomputing long prompts.
No FFN production kernel is changed merely because a microbenchmark exists.

## Measurement and iteration

Four fixed, different topics (systems, code review, lake ecology and library
planning) are repeated and sized with the serving tokenizer. Each stream carries
its own marker. A cold batch populates four independent caches; short continued
requests then make all four decode simultaneously. Request IDs, complete output
budgets, cached/fresh accounting, four-active decode samples, native batch width,
resident replay, expert-load waits and swap are checked together.

The maintained client supports `--workload diverse`. Its aggregate decode metric
uses one monotonic-clock window from earliest first output to latest finish:
`sum(output_tokens - 1) / shared_window_seconds`. Overlapping native decode
intervals must not be summed as sequential execution. Per-stream rates are also
reported; incomplete or EOS-shortened samples cannot qualify the full requested
output budget.

Without speculation, four output tokens per round require **100 ms or less per
round** to reach 40 aggregate tokens/s. FFN, projections, indexing/attention,
Engram reads, uploads, graph work and dispatch all share that budget. Synthetic
kernel estimates are used to reject implausible directions; actual HTTP output
is the completion gate. With speculation, the budget must use actual committed
outputs per verification round, not the number of proposals.

The first serving trial uses the exact four-stream AR target fast paths. If it
misses the goal, a profile of that run determines the next change. Speculation
would need batched target verification and enough physically admitted memory;
the existing per-session serial MTP loop is not four-stream batching. No reduced
context limit, fewer active streams, lower target precision, disabled adaptation,
or fabricated cache is accepted as a substitute for the requested result.
