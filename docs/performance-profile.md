# DS4.1 performance profile and target budgets

This document preserves the 2026-10-21 component profile and its historical
500-prefill / 10-decode qualification. For current overall throughput and the
remaining 750 / 20 TPS gaps, see [the updated performance analysis](performance-750-20-analysis.md).
The active 500 / 17 TPS goal remains tracked in [the campaign](decode17-campaign.md).
Historical kernel times below are not measurements of the current binary.

## What was measured

The feature-complete standalone server ran the official-checkpoint-derived
DS4.1 Flash 1017 model on the AMD495/gfx1151 machine. The native source is
`f7d662d`; its preceding functional qualification passed concurrent continuations,
cancellation recovery and strict shutdown. The profiling changes add optional
ranges without changing kernels, precision, graph selection or synchronization.

This run used the normal production memory policy: 73,728 context capacity,
concurrency two configured, one active request, 32 threads and MTP enabled.
All 7,680 compact baseline groups were initially resident. Expert weights retain
the adaptive compact baseline plus opportunistic native FP4 upgrades; the draft
uses its native prepared representation. Compressed KV remains F16. The run did
not use a diagnostic memory allowance or timing overlay.

ROCm's collector recorded kernel durations, grid/workgroup dimensions, HIP/HSA
API calls, transfers and application ranges. The application labels record GGML
dispatch operations and tensor shapes. `perf` sampled user-space CPU stacks at
99 Hz. A separate one-second monitor recorded per-thread CPU, faults and I/O.
The collector used the host's `/opt/rocm/lib` HIP runtime, verified from the live
process mappings. Its SDK clock was directly bracketed against Linux clocks;
`CLOCK_MONOTONIC` matches the trace, while `CLOCK_MONOTONIC_RAW` does not.

The raw artifacts are under `~/.cache/ds41-runs/profile-current/`. The full trace
is `full/server_results.pftrace`; measured analysis is
`full/analysis-spatial-phases.json`, with host analysis in
`full/cpu-io-notes.md`. Collection commands, resolved configuration, binary hashes,
request messages and process identity accompany them. These are local artifacts,
not dependencies of the serving project.

## End-to-end results and instrumentation overhead

| Profiled request | Prompt / actually computed | Committed outputs | Native prefill | Native decode | MTP acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm short | 1,024 / 1,024 | 32 | 6.381 s | 11.435 TPS | 0.850 |
| Cold 64K | 65,536 / 65,536 | 128 | 158.075 s, 414.588 TPS | 9.997 TPS | 0.769 |
| Continuation | 65,672 / 9 | 64 | 1.191 s | 10.789 TPS | 0.822 |

The continuation retained 65,663 cached tokens. Its nine-token prefill is an
incremental operation, not a cold 64K prefill measurement. Decode counts committed
outputs, including the first output supplied from prefill, and excludes rejected
speculative proposals.

Two controls used GPU inference on the same binary with ROCm tracing and
application ranges disabled; `perf` CPU sampling remained enabled. Neither
qualified for scored comparison because compact baseline coverage was incomplete.
The first stopped before requests. The second waited for recovery and ran one
explicitly unscored 1K prewarm, but coverage deteriorated. No matched normal-runtime
control or net instrumentation-overhead estimate is available. Repeating controls
indefinitely would hide the more important capacity problem described below.

Instrumentation materially changes CPU activity: approximately 80% of sampled
stacks in the full trace include ROCm profiler code. Four queue-interposition
threads dominate its CPU samples. Those costs must not be described as application
optimization opportunities. GPU timings below are measured under instrumentation;
a qualified control is still needed to interpret their relation to normal wall time.
Speculative yield and resident versions would also confound comparisons; there
is no justified per-component instrumentation correction factor.

## Later normal-runtime qualification

The final metadata-reuse build (`a052a2d`, fixture HEAD `0218750`) took **128.4025 s**
for a complete uncached 65,536-token prompt: **510.395 TPS**, with **11.444 TPS**
decode and **14.316 TPS** continued decode. Client cold TTFT was 128.4178 s.
All seven serving/lifecycle cases, full expert coverage, zero demand waits/swap
and strict shutdown passed. The requested 131.072-second prefill budget is met
by 2.6695 seconds. Exact binary, precision and evidence are in [STATUS.md](STATUS.md).
The metadata microtest predicted an opportunity; this whole-server run qualifies
the result, without assigning the entire 5.1795-second difference to that component.


The preceding selection-owner correction `c9bd3f5` retained 4,096-row prefill
batches in a normal run: **133.582 seconds (490.605 TPS)** for a complete cold
65,536-token prompt, **11.936 TPS** decode and **14.338 TPS** continuation decode.
All baseline coverage, concurrent/continued/cancellation cases and strict shutdown
passed without demand waits or swap. At that stage the target gap was **2.510 seconds**.
Source/binary provenance and scope are in [STATUS.md](STATUS.md), with artifacts
under `~/.cache/ds41-runs/selection-sizing/server/`. This is not a replacement
component trace and does not permit reallocating the older GPU bucket times.

After the profile, source `a1a7721` qualified the shared Engram scratch arena,
pinned Engram metadata and largest-physical-fit batch selection. The complete
cold 65,536-token prompt took **143.0422 seconds (458.159 TPS)**, with **10.814 TPS**
decode; continuation decoded at **14.518 TPS**. Internal prefill used 3,072 rows.
All baseline experts stayed resident with no demand waits, reclamation or swap.
Concurrent cold/continued requests, cancellation recovery and strict shutdown
passed in the same process. Evidence: `~/.cache/ds41-runs/engram-sharing/server/`.

That earlier whole-prompt target gap was **11.9702 seconds**, compared with the
131.072-second budget. This is a different build from the instrumented profile:
its improvement cannot be assigned to individual profile buckets without a new
trace, and it supplies no matched instrumentation correction. That run qualified decode while its prefill remained below target. See [STATUS.md](STATUS.md) for precision,
acceptance, output-count conventions and binary provenance.

## Where GPU time goes

These are correlated **GGML dispatch-group** kernel times. A dispatch can fuse
operations, so the labels describe the starting group, not isolated mathematical
operations. GPU durations and interval unions agree in these measured phases:
there was effectively no overlapping kernel execution to subtract. CPU scopes
are nested and must not be added to these GPU totals.

| Component | Complete cold prefill GPU seconds | Cold decode GPU ms / committed output | Continued decode GPU ms / committed output |
| --- | ---: | ---: | ---: |
| Bulk expert FFN | 61.060 | — | — |
| Other linear projections / GEMMs (`MUL_MAT`) | 40.186 | 27.600 | 25.443 |
| Adaptive expert FFN | — | 23.477 | 22.403 |
| Flash attention / KV access | 29.453 | 13.155 | 11.661 |
| Indexer scoring | 3.569 | 5.575 | 5.367 |
| Hyper-connections (`DS4_HC`) | 5.002 | 0.835 | 0.778 |
| Other GPU work | 9.997 | 8.942 | 8.431 |
| **All GPU kernels** | **149.267** | **79.584** | **74.083** |
| Phase wall time outside GPU kernel intervals | **9.237 s** | **20.426 ms** | **18.514 ms** |

The prefill marker envelope is 158.504 s, slightly wider than the server's native
158.075 s timer. The cold decode round envelope is 12.801 s, versus native
12.804 s. Continued rounds occupy 5.926 s, versus native 5.932 s. Different timer
boundaries account for these small differences. The per-output columns divide by all 128/64 committed outputs, including the
first output from prefill. The decode rounds themselves produce 127/63 outputs:
cold round-only throughput is 9.921 TPS and continued round-only throughput is
10.631 TPS. This normalization difference must remain visible near the target.
The residual outside GPU kernels contains CPU work, queue gaps, synchronization and I/O dependency waits; it is not
all dispatch overhead and is not a dependency-derived critical-path calculation.

The large prefill opportunities are bulk expert FFN, linear projections and
attention, together 130.699 GPU seconds. Optimizing a tiny normalization kernel
cannot close the prefill gap by itself. Decode is more balanced: both expert and
non-expert matrix work matter, followed by attention and the host/queue residual.

### Representative expensive kernels and shapes

The complete per-kernel count, sum and duration quantiles are retained in the
analysis JSON and `full/kernel-breakdown.csv`. The following totals cover the whole profiled cold request,
including its decode; the phase table above separates them.

| Kernel family / specialization | Calls | Total GPU time | Measured dispatch context |
| --- | ---: | ---: | --- |
| `ds4_flash_attn_d512_streaming_wmma_kernel<2,true,true,16>` | 428 | 28.067 s | Prefill attention; head dimension 512 |
| `mmb_routed_glu_kernel<128,128,32,64,48,true>` | 473 | 20.531 s | `DS41_BULK_FFN` |
| `mmb_routed_glu_kernel<64,64,16,32,48,true>` | 473 | 14.283 s | `DS41_BULK_FFN` |
| `mmb_routed_kernel<128,128,32,64,42,false>` | 473 | 12.596 s | `DS41_BULK_FFN` |
| `mmb_routed_kernel<128,64,32,32,42,false>` | 473 | 9.743 s | `DS41_BULK_FFN` |

For the common bulk FFN dispatch, hidden activations are F32 `[5120,3072]`,
routed IDs are I32 `[6,3072]`, and route weights are F32 `[6,3072]`. Examples of
linear dispatches include MXFP8 weights `[8192,5120]` with F32 activations
`[8192,3072]`, and batched MXFP8 `[4096,1024,8]` with F32
`[4096,3072,8]`. These are interface/storage types; the dispatch label alone does
not establish the internal arithmetic or accumulation type of every fused kernel.

Vendor GEMM symbols beginning `Cijk_...` and routed `mmb_...` kernels must not be
left in an unexplained generic bucket. Their correlated dispatch groups establish
linear versus bulk expert work here. Captured graph replay has whole-graph
attribution; capture-time host ranges are not replayed GPU node labels.

## Long-context prefill and KV effects

The final 1,024 prompt tokens span positions **64,512 to 65,536**: 1,023 rows in
the last bulk chunk, followed by one held-back paged token. This is 63K→64K,
not 64K→65K. Its observed CPU phase envelope is **6.326 s**, containing
**5.916 s of GPU kernels**:

| Component | GPU time in final 1,024-token envelope |
| --- | ---: |
| Bulk expert FFN | 2.746 s |
| Other linear projections | 1.222 s |
| Flash attention | 1.023 s |
| Indexer scoring | 0.372 s |
| Hyper-connections | 0.146 s |
| Remaining GPU work | 0.408 s |

Later layers execute truncated dependency cones; their row counts are not all
1,023. This is the actual schedule, not padded synthetic work. The short envelope
is not a substitute for the complete cold-prompt throughput. It confirms that KV
attention/indexing is material at long context, while weight/expert computation
still accounts for more GPU time.

## Host execution, loading and memory

The full profile records Engram reads on the asynchronous prefill stager and the
bounded paged Engram worker. Paged reads retain the existing pinned scratch;
completion is checked at the consumer boundary after independent CPU preparation.
A dependency wait can remain even though disk reads execute on another thread.
The Engram operation ranges include the admitted-scratch path, which previously
bypassed some text logging.

Resident expert access returns without demand I/O. Optional upgrades load in the
background; pressure can retire them before baseline groups. Extreme missing
baseline groups intentionally use the slow recovery path rather than rejecting
a request. The previously qualified bounded pressure/rollback/restart evidence
remains in STATUS.md; ordinary inference and that exceptional path are separate.

Observed cold-phase per-thread counters include about 465,000 minor faults and
zero major faults. The continuation has one observed major fault, on the
inference thread. CPU-clock sampling does not identify that fault's instruction
or backing file. Minor faults can be anonymous graph/scratch population; these
counts do not prove that pinned weights swapped or faulted from disk. The
sampled storage-read charge is only a few MiB and does not equal logical Engram
traffic or io_uring traffic. Profiling output also contributes substantial writes.

### Capacity-pressure diagnostic: the common path is not yet reliable

The scored full profile had no expert demand loads, waits, reclamation or process
swap. However, a subsequent same-build control exposed unstable baseline residency
under the normal memory policy. At its first ready snapshot, 22 of 7,680 groups
were missing and 437,944,320 bytes had been reclaimed. Waiting did not restore
complete coverage. An unscored 1,024-token / 16-output prewarm then incurred
477 demand-loaded groups (9,495,429,120 bytes), 19 demand waits totaling
**14.726 seconds**, and cumulative baseline reclamation of 10,590,289,920 bytes.
It finished with 54 groups missing. Its prefill was 19.930 s (51.379 TPS) and
native decode 9.805 TPS; these are pressure diagnostics, not normal benchmark
results. Evidence is in `control-settled/`, including `control-rejection.json`,
`final-capacity-metrics.json` and `cpu-io-notes.md`.

This is not evidence of swapping: process swap remained zero. Source/log audit
shows that the initial 22 groups were reclaimed by the explicit MTP startup
handoff, covering a 431,632,384-byte deficit rounded to 437,944,320 bytes.
Moderate pressure does not directly evict baseline groups. Subsequent demand
loads replaced other resident groups when fresh physical-headroom checks could
not admit growth; background recovery then remained below its reserve threshold.
The precise cause of the startup accounting discrepancy is not yet established.
The bank's opaque platform allowance is reserved but has no measured physical
credit; already materialized control overhead is a hypothesis, not permission to
credit the whole allowance. This policy chain can send an ordinary request into
the intentionally slow emergency path. The first performance task is to reproduce and correct that
behavior with small capacity-policy tests, then verify stable full coverage in a
normal run. Do not lower the host safety margin or override memory pressure merely
to obtain a passing benchmark. The common-case expert demand-wait budget is
**zero**, with asynchronous upgrades continuing independently. Engram reads remain
a separate, intentional dependency.

## Target budgets and next experiments

The hard requirements are **100 ms per committed decode output** and
**131.072 s for the complete cold 65,536-token prefill**. A budget is a proposed
allocation, not a measured optimized implementation. Normal-runtime budgets still need calibration against a qualified control; these
allocations are engineering proposals, not demonstrated attainable timings.

Decode must account for speculation. The cold trace has 57 rounds producing the
remaining 127 outputs after the prefill output: **2.228 committed outputs/round**.
At that acceptance, 10 TPS permits about 223 ms/round. A more useful engineering
budget is **180 ms/round**, which still gives 10 TPS if the workload delivers only
1.8 committed outputs/round (12.38 TPS at the observed 2.228 yield):

| Component | Observed profiled ms/round | Proposed ms/round budget |
| --- | ---: | ---: |
| Linear projections / GEMMs | 61.98 | 50 |
| Adaptive expert FFN | 52.72 | 45 |
| Flash attention | 29.54 | 27 |
| Indexer scoring | 12.52 | 12 |
| Other GPU work | 21.95 | 20 |
| Host/queue/wait residual | 45.87 | 26 |
| **Total** | **224.58** | **180** |

This budget needs roughly 20% less round time under the instrumented accounting.
Some apparent host reduction may already be explained by removing the collector;
a future qualified control must determine how much is an actual engine requirement. The
budget does not assume that every workload has the same speculative acceptance.

A proposed cold-prefill allocation, expressed against the measured profile,
is 52 s bulk FFN, 34 s linear work, 22 s attention, 3 s indexer, 4.5 s
hyper-connections, 8 s other GPU work and 7.572 s outside GPU kernels:
**131.072 s total**. This asks the main bulk kernels for about 15% less time and
attention for about 25% less time, rather than assuming many unrelated 2% gains
will add up. The present evidence cannot establish how much of that gap is instrumentation.

First correct unstable baseline residency and qualify a normal control. Then
prioritize measured uninstrumented host gaps and the large routed bulk FFN /
projection / attention groups. Reuse existing
kernels where they fit the measured shapes. Qualify changes with small synthetic
operator tests first, then the actual server at 64K. Preserve adaptive precision,
pinning, asynchronous loading, KV reuse and multi-stream correctness. Do not
claim progress by disabling those features or by counting speculative proposals
as output tokens.

## Follow-up kernel screens

These are synthetic component experiments after publication of the profile,
not replacement server-throughput results. They use actual DS4.1 dimensions and
serialize GPU work through the shared lock.

**Vendor projections:** hipBLASLt did not improve the large projection shapes.
At 3,072 rows, best Lt totals were approximately 9–34% slower than existing
hipBLAS across query B, output B, shared up/down and grouped output A. The
1,023-row grouped case showed a small total-time advantage without a GEMM-time
advantage, insufficient to justify integration. Both paths used BF16 operands
and outputs with F32 accumulation; Lt changed some BF16 results. The standalone
conversion kernels were scalar equivalents, not the production vectorized
implementation, so absolute total times are component diagnostics. Fixture,
correctness comparisons and raw runs are in
`~/.cache/ds41-runs/projection-vendor/report.md`. No runtime change was selected.

**Attention tile configurations:** all six existing combinations of 1/2/4 head
groups and 8/16 waves were tested at 64K position with D512, 64 heads, 512 indexed
keys, 128 raw keys, F16 KV and compression ratios one/two. At 3,072 rows, the
production 2-group/16-wave configuration remained fastest at about 61.4 ms per
complete attention operation. At 1,023 rows, 2-group/8-wave reduced about 24.8 ms
to 22.2 ms, roughly 10.5%, with tiny reduction-order differences (NMSE around
1e-11). This does not establish a large whole-prefill improvement, and no
production policy change was selected. See
`~/.cache/ds41-runs/attention-prefill-variants/audit.md`.

These screens argue against assuming that a newer vendor API or a different
launch geometry is automatically faster. Existing production choices already
win several of these comparisons; further work needs a measured bottleneck and
representative shapes rather than replacement for its own sake.


**Existing dense BF16 matrix engine:** a later model-free screen tested both
existing WT2 tile shapes on query B, output A/B and shared up/down at 1,023 and
3,072 rows. Every case was slower than the current hipBLAS path. Both paths used
BF16 operands/output with F32 accumulation; complete output comparisons had
NMSE at most 4.61e-8. The profile-weighted subset of five 3,072-row shapes was
3.73 times slower, not a whole-model estimate. No runtime change was selected.
Evidence and arithmetic limitations: `~/.cache/ds41-runs/dense-wt2/report.md`.


**Attention at 4,096 rows:** the six existing variants were rechecked with 512
causally valid indexed rows and compression ratios one/two, ending at position
65,536. Production 2-group/16-wave remains selected. The 8-wave mean was 1.01%
faster for ratio one and 0.68% slower for ratio two, within larger pass-to-pass
drift. Even an optimistic all-ratio-one extrapolation saves only 0.27 seconds,
short of the current 2.510-second gap. Full-output comparisons confirmed tiny
8-wave rounding changes. Evidence: `~/.cache/ds41-runs/attention-prefill-4096/report.md`.

**Batch occupancy:** model-free native compact FFN tests at 384/256/192 active
experts improved per-token time by 15.7–20.0% at 4,096 versus 3,072 tokens. At
144 active experts it regressed 10.6% as the expert crossed a token-tile boundary.
All eight CPU-oracle checks passed. Inactive 16-column WMMA fragments are already
skipped; lower nominal padding does not imply proportional arithmetic savings.
These are component results, not a universal larger-batch rule. Evidence:
`~/.cache/ds41-runs/ffn-batch3072-4096/report.md`.
Serial graph metadata allocation is another measured CPU cost. A CPU-only probe
uses the real pinned owner pool, mandatory bank/provider, `PinnedGraphMetadata`
and `pinned_ggml_init`, constructing 300 descriptor nodes per context. Five
alternating batches of ten contexts at the production 176 MiB attention metadata
size measured median 4.667 ms per fresh mapping versus 0.012 ms when retaining
one mapping. It excludes GPU work; multiplying the difference by 640 layer/band
calls gives approximately 2.98 CPU seconds of opportunity, not a measured
end-to-end speedup. Raw source and results are in
`~/.cache/ds41-runs/stager-metadata-cpu/`.

The normal serial stager now lends one pinned metadata mapping sequentially to
attention and its large FFN graph. Native capture keys are retired before reuse;
live context leases reject reuse or growth. The mapping retains one existing
MAX(attention, FFN) reservation, while HC and Engram remain separate. Scratch
release/cache teardown retires the owner. CPU ownership/lifecycle checks and
HIP-config graph syntax passed; actual GPU and full-server performance
qualification of this change remain pending.


Integrated metadata reuse (`a052a2d`, GPU fixture `0218750`) passes all 89 CPU
checks and an actual HIP graph fixture under GDB. Repeated graphs across five
shape/capacity transitions match independent metadata allocations and a CPU
random-data oracle; native graph retirement and strict provider detach complete
with zero physical/used tickets. Evidence: `~/.cache/ds41-runs/metadata-reuse/`.
A fresh normal 64K/lifecycle run is in progress. Component allocation timings
remain an opportunity estimate until that terminal server result is available.
