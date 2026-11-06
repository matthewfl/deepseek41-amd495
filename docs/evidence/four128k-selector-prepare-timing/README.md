# Four fresh128K streams with selector GU and preparation telemetry

The completed run measures **569.632 aggregate fresh prefill TPS**:
524,288 fresh tokens across four131,072-token streams in **920.398079s HTTP
wall**. All prompts are uncached; all four requests and native/controller/
launcher/sampler processes exited successfully. This is below the prior
573.333TPS lightweight result, not a demonstrated serving improvement.
Root independently reproduced the subphase partition. No kernel profiler was
attached. The raw artifact is
`~/ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1`.

The source/tools16pins and all5snapshot runtime pins match the launch plan.
The raw log/summary/completion hashes and audited source hashes are in
analysis-receipt.json. This offline analysis did not mutate the raw artifact.

## Current macro wall and comparison

| Owner-thread phase | Current s | Prior lightweight s | Observed difference s |
|---|---:|---:|---:|
| Member preparation | 520.419 | 494.064 | +26.355 |
| Packed FFN graph compute | 364.012 | 386.477 | −22.465 |
| Member finish | 25.255 | 23.924 | +1.331 |
| Cohort residency | 920.138 | 914.144 | +5.995 |
| HTTP shared fresh-prefill wall | 920.398 | 914.457 | +5.941 |

These noninterleaved observations do not causally assign the FFN reduction to selector GU or the
prepare increase to instrumentation. Cache/adaptive state, clocks, scheduling
and implementation changed. A source audit below finds no telemetry-induced
GPU work, but does not prove CPU instrumentation has exactly zero cost.

## Preparation partition

All values are **host elapsed wall spans around existing synchronized engine
operations**, not GPU kernel service or GPU utilization. The engine contributes
512.843653s; stager work outside its counters contributes7.575098s. Together
they close to the520.418751s macro prepare span.

| Preparation subphase | Seconds | % prepare | % HTTP wall |
|---|---:|---:|---:|
| HC attention prelude | 41.322 | 7.940 | 4.490 |
| Attention graph construction/allocation | 0.666 | 0.128 | 0.072 |
| Attention graph execution, including projections/indexer/KV/attention | 368.804 | 70.867 | 40.070 |
| Attention readback | 0 | 0 | 0 |
| HC attention postlude | 9.274 | 1.782 | 1.008 |
| HC FFN prelude | 46.602 | 8.955 | 5.063 |
| Other engine preparation | 46.175 | 8.873 | 5.017 |
| Stager preparation outside engine counters | 7.575 | 1.456 | 0.823 |

Graph construction at0.666s is too small to explain the large preparation
budget. The368.804s execution bucket is **not pure attention**: its graph
contains Q/KV and output projection GEMMs, indexer work, attention, conversions,
cache writes and other graph operations. An algorithm proposal must resolve
that bucket further rather than assign it all to QK/PV.

Nested HC build/compute counters are diagnostic subsets of the HC parent
spans; they are not added again. Engram apply32.179292s is likewise a separate
diagnostic: on this path its device application precedes HCpre and lies within
other engine preparation. Its zero read/wait counters do not mean no NVMe
traffic: immutable Engram lookup runs asynchronously under different timing
ownership. No extra disk timing is invented here.

The cohort has10,240 prepare calls:5,220 normal,248 KV-only,4,772 with no
completed engine graph. Normal queries have5,044 full2048-row and176 clipped
calls; KV-only has248 full calls. The zero-engine calls carry zero rows and
zero failed calls. Outer group spans sum to520.442146s,23.395ms above macro
prepare from small timer/ROCTX boundary differences (~2.3microseconds/call).
The partition uses macro minus engine total, not that slightly larger outer
sum. All call counts, status and engine accounting checks pass. This full run
now dynamically exercises the KV-only and zero-engine groups that the small
qualification did not.

The1000TPS target requires396.110s less HTTP wall. Even zero-cost removal of
the entire368.804s attention graph execution bucket would leave551.594s,
about950.5TPS; this is an impossible-deletion accounting illustration, not a
feasible kernel proposal. It reinforces that no small build/copy adjustment
or isolated short-path improvement can close the target alone.

## Telemetry side-effect audit

Actual prepared-boundary source path is `deepseek4_graph.cpp:13462–15900`.
The phase validates Dense attention, rows>5, a one-layer slice, no verify hooks,
no output logits, and no pipeline owner. `step_impl` in
`adaptive_prefill_stager.cpp` only supplies the previously null pointer; it
adds no backend call. All reachable `if(telemetry)` blocks perform elapsed-clock
reads and integer counter updates, not allocation, dispatch, synchronization or
tensor reads. Existing graph_compute already synchronizes in
`ggml-backend.cpp:481–485`; the phase/stager fences also predate this change.

Callee audit, not just caller inspection:

- `deepseek4_engram_apply.cpp:392–412`, device application: runner.run_device
  executes identically before the conditional. The pointer only adds elapsed
  time after completion. Host application374–389 and key reading354–371 have
  the same counter-only conditional. In this admitted path retained pinned
  keys bypass the synchronous key-read fallback entirely.
- `engram_read_ahead.cpp:122–133`, if encountered by another layer-major path:
  mutex/CV wait is outside the conditional; only elapsed accounting depends on
  the pointer. The actual coordinator has its own pinned asynchronous reader.
- Indexer construction/selection in the actual wide Dense graph receives no
  telemetry pointer. The pointer-taking verify/exact-tokenwise attention
  helpers at graph.cpp14642/14654 are alternative branches excluded by the
  validated Dense/no-hooks/wide-slice conditions.
- The standard whole-model layer-major branch requires layer_begin0 **and**
  last-shard, impossible for a one-of40-layer slice. Decode/fused-verifier paths
  require one/few tokens or verify hooks. Recursive ratio splitting is bypassed
  by the required monolithic layer-band mode. The pipeline-join branch is
  excluded by the phase's null-pipeline invariant. Deferred packed FFN means
  the in-function monolithic FFN evaluator is not called by prepare.

Thus passing telemetry does not select a different GPU engine or inject GPU
operations on this observed path. Remaining overhead consists of CPU clocks,
integer additions, fixed per-call aggregation and bounded final logging; its
wall effect is not separately measured. The26.355s increase cannot be called a
GPU instrumentation side effect from this source, nor causally attributed to
any other mechanism without a matched comparison.

Reproduce the exact CPU partition:

```
python3 bench/analyze_cohort_prepare_timing.py \
  --log docs/evidence/four128k-selector-prepare-timing/cohort-reports.log \
  --http-wall-seconds 920.3980785699969 --output /tmp/prepare-analysis.json
```

## Consequence for the next architecture

Attention-graph execution and packed FFN together occupy 732.817s; all other
work occupies 187.581s. Holding that other work fixed, their combined budget
for1000TPS is 336.707s: **2.176× combined throughput**.
Even halving both gives 553.990s, approximately **946.4TPS**.
Neither deleting FFN alone nor deleting attention-graph execution alone
saves the required396.110s. These are serial accounting bounds, not hardware
roofs or forecasts. A successful plan must materially improve both major
compute paths, or also reduce the remaining HC/Engram/transport work.
The compressed-IQ2 staging experiment targets a profiled operand-delivery
dependency inside FFN; it cannot by itself establish1000TPS.
