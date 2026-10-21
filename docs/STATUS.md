# Current state

2026-10-20. This file distinguishes implemented code from integrated qualification.
The intended behavior is defined in [design.md](design.md).

## Implementation

| Area | Current implementation | Remaining qualification or work |
| --- | --- | --- |
| Standalone server | One repository builds HTTP serving, native execution, GGML kernels and checkpoint conversion. | Current-build full-model acceptance. |
| Official checkpoint initialization | Server-owned catalog, tokenizer/Engram metadata, expert quantization, resumable conversion and checkpoint-bound artifact publication/reuse. | Full official conversion is running; native startup from its output remains unverified. |
| Numerical representations | Preparation preserves BF16 and official FP8 codes/scales through existing MXFP8 layout; compact baseline is IQ2_XXS gate/up and Q2_K down. Official FP4 upgrades retain separate original scales. | Full-model validation of newly prepared artifacts; additional compact tiers. Native F32 HC storage and BF16 Engram execution casts are implemented; the Engram GPU reference fixture passes. |
| Memory adaptation | Automatic optional allowance follows Linux available memory, PSI and cgroup signals; unused MTP reservation is acquired on demand. Pinned owners, completion leases and optional-first reclamation are implemented. | Integrated pressure/recovery and request latency tests. |
| Expert demand loading | Bounded catalog demand queue and GGML dispatch hooks restore routed groups with leases; ordinary fully resident path avoids route readback. | Live GPU eviction fixtures and actual serving under pressure. Paged and speculative learning both use journal-only transactions; they retain no full-model expert roster. |
| Idle quantization | Actual activation capture, per-expert mismatch evaluation, candidate persistence/revalidation and ready publication. Short-request capture and terminal idle collection are now wired. | Actual DS traffic producing and publishing learned replacements, with restart/rollback validation. |
| HTTP lifecycle | Worker exception boundaries, strict request framing, streaming, disconnect cancellation and shutdown. | Continued full-model concurrent serving qualification. |
| Concurrent serving | Normal local text-only autoregressive configuration selects the existing gathered paged engine for 2..4 streams; bulk staging is selected from workspace capabilities. Missing experts use invocation-local demand loading. MTP, vision, distributed execution and paged KV offload remain unsupported. | Host tests exercise real HTTP scheduling, two-slot admission/decode/retirement and paged-prefix restoration. Actual two-stream DS numerical/KV-isolation and performance qualification is still required; removing experimental opt-in flags does not establish that qualification. |
| KV reuse | Serial continuation retains a live KV alias. Adaptive paged serving retains full compressed pages by reference, privately copies one partial tail page, and snapshots the bounded raw ring, compressor/indexer state and Engram history. Prefix-aware admission reserves only suffix pages; active inference retains its own page leases when cache entries are evicted. No sequence-level expert precision roster. | Model-free page ownership, partial-tail fork, exact state restoration and shared-prefix admission tests pass. Actual DS continued-request and concurrent GPU numerical/performance qualification remains required. |
| Engram | NVMe row lookup, read-ahead workers, parallel readers and io_uring batching remain in the native executor. | Current-build latency/overlap profile at 64K. |
| MTP | Official draft preparation, explicit reserve transitions, bounded touched-row rollback and position-aware speculative sampling are implemented. | Preparation supports the separate official MTP artifact; full artifact conversion, supported launch integration and adaptive speculative transaction qualification remain. |

Cold bulk prefill can stop at an exact checkpoint boundary, import only newly
completed compressed groups, save bounded rolling state, and resume the same
staging cache. It does not send a large remaining prompt through token-wise
prefill merely to retain a checkpoint. Optional cuts shorter than six tokens
are skipped on this bulk path; short gathered prompts can still capture them.
Restored prefixes currently prefill their uncached suffix through the gathered
engine; accelerating very long restored suffixes remains future work.


The experimental adaptive prefill stager does not perform the earlier suffix/KV-only
work reduction. Its recorded 65,553-token case schedules 2,622,120 FFN rows rather
than 1,346,344. This is not a measurement of the default launch path. The default
layer-major path's causal-tail reduction was observed in the current 1K run.

## Current measurements

The first current-source HTTP sample used an explicit existing IQ2/Q2 prepared
import, single-stream strict decode, and no prefix reuse. At 1,024 uncached input
tokens it measured 7.364 seconds prefill and 2.753 seconds for 32 committed output
tokens: **139.1 prefill TPS and 11.6 decode TPS**. These are short-context results,
not qualification of either 64K target.

The subsequent 65,536-token request failed early in prefill with an uncaught
`std::bad_alloc`; there is no valid 64K result. A separate small CPU reproducer
then exposed a pinned-metadata allocator defect: retired allocations above the
standard pool's size limit were never reclaimed by its monotonic upstream. That
allocator now uses bounded coalescing free spans inside the same pinned mapping.
The reproducer fails before the fix and passes afterward, including concurrent
retirement. A subsequent GDB run localized the actual 64K throw to a different
issue: optional-promotion pressure paused mandatory admitted HC workspace
allocations. The admission bank now distinguishes these cases. A focused GPU
fixture passes; full-model verification is in progress. Initial prompt HC
replication also now uses bounded GPU staging instead of a full host copy.

The following retry continued past first-chance AMD-runtime exceptions and
confirmed a real GPU-heap failure: HIP returned out-of-memory, the 2,390,786,048-byte
graph allocation and its retry failed, and HTTP reported `prefill_failed` at
layer 0. Host RAM availability and the 160 GiB GPU heap are separate constraints.
An automatic locked-host mapping fallback for already-admitted graph buffers is
now implemented; its allocator/kernel fixture passes and a new full-model
retry is loading. It preserves explicit physical admission and does not enable pageable
managed-memory fallback.
The first fallback-enabled full-model retry still failed because the tracked
reservation wrapper did not forward its provider's placement permission. The
original GPU test forced explicit placement and missed that integration seam.
The wrapper now forwards the capability, and a regression checks both permitted
and denied tickets through the same binding used by serving. The corrected GPU
test passes; another full-model retry is loading. No 64K rate is established yet.
The 64 MiB GPU copy fixture measured 243.0 GB/s native-to-native, 239.4 GB/s
native-to-mapped, and 238.0 GB/s mapped-to-native, counting read plus write bytes.
This supports the placement choice on this UMA machine; it is not an inference
throughput measurement or proof that all kernels have identical mapping costs.

The same process subsequently completed a cold 1,024-token request after the
error: 173.3 prefill TPS and 9.73 decode TPS for 32 output tokens. This verifies
request recovery and the new bulk path at short context, not either 64K target.
Actual journal usage appeared on subsequent requests, but activation samples were
dropped while maintenance pressure was active; live learning is still unqualified.

Mixed-codec bulk FFN now reads the currently published expert pointer/codec tables
rather than always using static compact weights. Model-free GPU tests passed for
native FP4, compact and mixed routes, including real 5,120/2,304 matrix geometry.
The largest observed output NMSE against the single-token codec kernels was
0.000121. Compact small-chunk execution uses BF16 grouped tiles rather than the
older MMQ activation rounding. This numerical screen does not establish model
quality or end-to-end throughput. Native HC mirror, BF16 Engram and native MXFP8 projection/apply GPU checks pass.
The speculative five-row fixture exposed a canonical dispatch change above four
rows; an independent single-token reference now tests the intended decode
arithmetic without relaxing the tolerance. The updated q2–q5 GPU checks pass
for explicit and implicit token positions; q5 error against independent one-token
references is 2.8e-15 NMSE.

Raw baseline output is local data under
`~/.cache/ds41-runs/current-baseline/`; it is not tracked source. The measured
binary predates subsequent checkpoint, KV, sampling and demand-loading changes.

The earlier preserved configuration measured 513.51–520.29 prefill TPS and
11.77–11.93 strict decode TPS after 65,553 uncached input tokens. Those historical
measurements are comparison evidence, not current-build acceptance results.

## Verification and immediate priorities

- Latest completed integrated CPU run: 30/30 targets pass, including real
  checkpoint-converter byte/resume checks and pinned arena retirement.
- Native model-free HTTP/disk lifecycle and CLI checks pass against the
  repository-built server sources. Tests cover streaming, continuation without
  snapshot copies, malformed framing, 400/500/503 handling, cancellation, shutdown,
  disk restart and corruption. These do not establish actual DS behavior.
- The sampling handoff fixture passes through the real journal consumer, pinned
  worker, expert quantizer and artifact store with improved held-out mismatch.
- Demand catalog, demand-restored graph execution and updated sample capture GPU
  fixtures pass. Initial HC replication also passes with bitwise four-copy
  equality, including an odd staging tail. These remain component checks.
- An official-checkpoint dtype audit found F32 HC matrices and BF16 Engram affine
  parameters that the legacy-import path did not support directly. Native HC
  support and explicit F32 Engram execution casts are being implemented; the new
  prepared artifact is not yet qualified.
- The 64K failure must be localized and resolved before recording throughput.
  Work remains decode-first: at least 10 decode TPS at 64K, then at least 500
  uncached prefill TPS at 64K. No completion claim has been made.

Full checkpoint conversion can take substantially longer than a benchmark. It is
paused during GPU throughput measurements to prevent CPU and NVMe contention from
contaminating results. Each benchmark has a maximum ten-minute deadline.
