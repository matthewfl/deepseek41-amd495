Admitted EAGER HIP replay prototype
==================================

This is opt-in (`GGML_CUDA_EAGER_REPLAY=1`), compiled only for HIP builds without
`USE_CUDA_GRAPH`. It does not change the normal default. The runtime arms only
its synchronous, direct fused-verifier invocation and owns a fresh resident
baseline lease through `ggml_backend_graph_compute`, whose public wrapper drains
the backend before returning. `end` drops the invocation proof; it is not held
permanently by a cached executable. Opaque caller proofs are a runtime contract,
not a type that the backend can authenticate.

Backend behavior is one eager warm/materialization, one capture-and-launch, then
replay for matching calls. Capture covers only inner evaluation, after existing
setup and caller input uploads. Other unscoped graphs continue eagerly and do
not directly replace the executable. A real arena backing retirement still
invalidates it. The cache holds one executable, not a blanket whole-server graph.

Admission requires an installed provider, existing bounded legacy pool, arena
mode, complete operator sizing, local stream0 and no concurrent stream region.
Backing must be materialized before capture. The pool guard permits only
metadata allocation/free from that same preallocated arena during authorized
capture: physical allocation, retirement, growth or legacy fallback remains
forbidden. Known HIP host buffers are accepted only on the integrated device;
arbitrary CPU and split buffers are rejected. MMID (including its host-sort
fallback), collective/mailbox MOE_FUSED, prefill-capture and bulk-FFN operations
are initially rejected. Host indexer-capture requests, installed per-node trace
callbacks (including ROCTX) and CUDA debug dispatch observers run eagerly to
preserve their host-side effects; kernel-only SDK tracing remains possible. This is deliberately narrower than pool-size eligibility.

The key compares a bounded full ordered byte signature, not a hash or UID:
node and every source identity, operation/type/shape/strides/flags/op parameters,
extra/data/buffer/view pointers, device/stream, all thread-local dispatch overrides
and relevant GGML/LUCE environment.
Device input contents are intentionally omitted. Adaptive FFN roster contents
may change at the same GPU table address: its kernel sequence includes both
codec paths and reads current format/pointer tables and route IDs on the GPU.
A fresh per-call lease still must pin the current weights.

Limits are one executable, 8192 GGML nodes, 8192 captured HIP nodes and 8MiB
serialized signature. Signature capacity is allocated from the existing admitted
metadata allocator after an exact size pass; growth frees the previous buffer
first. Exceeding a limit falls back, rather than silently raising it. The HIP
Graph/GraphExec opaque allowance is one conservative 64MiB subdivision of the
provider's existing reserved opaque allowance. It creates no new bank charge or
capacity. This is NOT a measured or enforced physical bound on the driver's
private graph allocations; HIP exposes no such bound here. Actual process/private
memory deltas must be observed before a stronger memory claim.

Graph range invalidation conservatively evicts the one-entry cache before tensor
or graph metadata is freed. Arena retirement evicts before backing free;
backend teardown drains and destroys executables. Backend-scoped provider change
retires the state and its signature/provider owner. Device-wide detach refuses
while an opaque executable permit is live, requiring its backend owner to retire
first. Ordinary capture/instantiation incompatibility ends/cleans capture and
falls back eagerly. A launch failure may have queued writes, so it fails closed
instead of rerunning sample/journal mutations. Unexpected drain/destruction
failure also fails closed.

Atomic fixture statistics and a single terminal
`[cuda-eager-replay-summary]` expose captures, replays, warmups, evictions,
key_misses, fallbacks, scope_eligible, graph_nodes and literal last reasons.
Actual replay count is necessary: one cache entry may thrash across real
position/compression variants, and a real graph may exceed the initial limits.
No throughput benefit should be claimed from source feasibility or capture count
alone. A normal default-off HTTP run remains the qualification baseline.

Parent-coordinated maintained fixture validation completed under GDB in 0.54s,
with 39 actual replay executions and a clean exit. Random model-free q2/q3/q5
MXFP8 graphs match eager outputs bit for bit across changing device inputs.
Numerical op-constant and thread-local dispatch changes force key misses and
fresh capture; explicit graph/weight range invalidation evicts before retirement.
Null resident proofs and absent admitted arena refuse replay. Proof lifetime
covers the synchronous GPU drain and ends with the scope. Teardown leaves the
opaque subdivision and workspace bank clean.

The expanded actual adaptive-FFN fixture also captures one graph with random
independent official IQ2/Q2_K and native4 payload owners, changes compact/native
roster contents at unchanged graph/table addresses, requires actual replay and
compares output plus sample journal against each state's eager oracle. This
checks dynamic GPU format dispatch and exactly-once journal mutation, not a
small stand-in for the production adaptive op. All payload owners remain alive
through invalidation and graph release.

These are component correctness/lifetime checks. They do not establish real
verifier cache hit rate, lower latency, memory delta or end-to-end target quality.
The normal fixed-q3 64K replay run is the next performance/quality gate. At this
point performance is **unqualified**: no TPS improvement or >=17TPS outcome is
claimed. One-entry position/compression churn and the 8192-node/signature caps
may limit replay; the terminal summary must demonstrate actual use before
interpreting full-model rates.
