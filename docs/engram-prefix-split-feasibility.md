# Engram dependency split: source feasibility and bounded experiment

Source-only proposal, not implemented or measured. The first experiment should
retain the current two-table reader, execute a key-independent GPU prefix while
that worker reads, wait for the existing complete cohort, upload all keys, then
execute the suffix. This introduces no duplicate target math or additional I/O
thread/scratch. Prefix node count and GPU time are still unmeasured; no latency
gain is promised. Current early-cohort prefetch qualification should finish
before any implementation or build.

## Cut and allocation identity

Engram enters before target layers1 and14 in this checkpoint. The graph builder
creates each table slice at `deepseek4_fused_verify.inc`951–975 and passes it into
`deepseek4_build_engram_apply`. Its first materializing key consumer is the
`engram_wkv @ keys` projection (`deepseek4_engram_apply.cpp`82–100).

Derive the cut for each actual graph from dependencies on `ex.engram_keys`,
following both sources and view ancestry. Cut before the earliest COMPUTE node
that depends on those keys. Metadata-only views, reshapes and permutations need
not block execution. Never hardcode a node index: q, position, compression phase
and graph owner can alter node ordering. Explicitly verify the selected prefix
has no key reader and includes useful layer0 work; source traversal suggests
this is possible but does not establish its size. If dependencies are pulled
ahead of layer0, the prefix may be too small to justify a split.

Use views of the ORIGINAL allocated graph, retaining its GGML context, gallocr,
tensor buffers, mapped state, page maps and input owners. `ggml_graph_view`
(`ggml.c`8524) retains the original node array slice, use counts and visited hash
set. Original allocation lifetime analysis already preserves values needed by
later nodes. Do not independently allocate prefix/suffix tensors or mark a new
boundary by re-running producers. Upload the full Engram key tensor only after
the worker finishes and before the first dependent suffix operation.

## Arena and replay boundaries

Original GGML storage can remain identical; original backend scratch plans and
HIP executables cannot simply be reused. Each public graph compute clears Q8
memo owners, sizes its own pool envelope, and begins/ends a two-region arena
scope (`ggml-cuda.cu` graph-compute boundary). `pool-two-region.h::begin_graph`
requires no live owners and resets both bumps; retained offsets depend on the
slice's transient bound. No memo or transient pointer may escape the prefix.

Before mutation, qualify BOTH slices and their fusion/scratch estimates against
the EXISTING admitted pool. Slicing can change fusion eligibility, so a smaller
node set does not alone prove a smaller execution envelope. After the prefix
retires every C++ scratch owner, the suffix gets its own stable plan over the
same admitted physical backing. A backing generation change invalidates both
old assumptions. Keep the prefix eager initially and warm/capture the suffix
independently; do not launch an old whole-graph executable. This can retain four
suffix variants in cache4 without allocating four additional prefix executables.
Numerical and actual capture/replay counter assertions are required.

## Invocation ownership and failure

The current resident lease is local to `ds4_fused_graph_compute`. A split needs
one invocation owner spanning prefix submission/completion, CPU I/O wait, key
upload, suffix execution and final synchronization. Acquire it after the one
ordinary `before_graph` publication. Do not publish promotions again at the
artificial boundary. Keep original graph/input owners alive through the final
drain. No cancellation path may release the proof with GPU reads outstanding.

The first experiment may submit the prefix asynchronously on stream0, wait for
the unchanged two-table worker, upload the full key payload, and run the suffix
on that same ordered stream. Event/exception cleanup must drain a submitted
prefix even if I/O fails. A synchronous prefix is also a useful simpler control:
the CPU waits for GPU while the independent I/O thread continues.

Fallback is allowed ONLY before prefix mutation. After a prefix runs, a later
failure must cancel/rollback the round; restarting the whole graph would double
KV, HC, journal and compressor effects. `DeepSeek4PagedTargetRound::verify`
saves rollback state before `run`; `cancel` drains and restores that snapshot.
The existing adaptive paged transaction must remain live and discard its
observations on the new partial-execution failure path. Add an explicit fault
test: successful prefix, failed Engram read, drain, then byte-identical KV/HC,
CPU Engram history, observations and slot position versus the original prefix.
Also test cancellation at the wait, full rejection, partial acceptance,
all acceptance, continuation, and q1–5 with the maintained random model.

## Scope limit and decision test

Keep histories private until all table reads succeed, as today. Do not add
per-table completion in the first experiment. A later layer14 split would need
separate ready/failure states and stable per-table payload regions: the shared
reader scratch is reusable after table1 decode, but only its distinct key output
may be uploaded while table14 reads. No history can publish on table1 success
alone. That larger pipeline is outside this bounded first test.

Measure original versus split full-sync wall time with the SAME random inputs,
original allocations and graph variants. Separately record prefix nodes/GPU
time, exposed consumer wait, suffix captures/replays and admission/eviction
counters. Include a controlled delayed reader to prove actual overlap and
partial-failure cleanup, plus unchanged real-reader behavior. Charge every new
control/payload owner explicitly; first-stage design requires no new I/O owner.
Reject if a small prefix or extra graph boundaries erase the wait reduction.
Never extrapolate a synthetic overlap result directly into serving TPS.
