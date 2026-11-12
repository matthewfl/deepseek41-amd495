# Binary indexer implementation and 64K measurements

Measured on AMD495/gfx1151, 2026-10-22. The binary shortlist and original-score
rerank are implemented in the standalone engine. **The complete indexer pipeline
has not demonstrated a speedup:** the final real-input component test takes
0.460 ms versus 0.242 ms for the existing scorer plus top-512. Exact indexer mode
therefore remains the normal default.

## What changed

The engine packs 128-dimensional indexer keys into sign bits plus a per-key
mean-absolute scale, computes approximate scores, selects an oversized shortlist,
recomputes original scores for those candidates and selects the final 512 IDs.
The final implementation reuses the existing WMMA tile layout for the binary
scan and the original WMMA scorer for reranking. Original post-QAT queries and
signed head weights are preserved. The main KV attention calculation is unchanged.

The first DP4/INT8-query prototype was replaced after measurements showed that
it lost the original scorer's efficient matrix tiling. That prototype and its
runtime switch were removed from the current native implementation. An earlier
WMMA measurement of 0.411 ms was not stable across the final qualification;
0.460 ms is the retained final unprofiled measurement, not a claimed robust gain.

This first version applies only one-to-five-column decode/verification
queries. Wide prefill batches retain the existing exact scorer. Candidate-block
producers also stay exact; readers preserve their original block eligibility.
Masks, physical row mapping, shared selections, rollback and restored prefixes
retain their existing semantics. Packed keys and sorting scratch are graph-owned.
Keys are repacked per execution, avoiding a second persistent-cache coherence
protocol. [Implementation and manual configuration](binary-indexer.md).

## Real 64K-context component test

The control server prefills 65,536 tokens and generates 128 outputs, then completes
an ordinary continuation. Only **after those timed requests**, a separate
continuation arms the capture hook. The captured query is at position **65,735**,
with 32 indexer heads of width 128 and **32,868 logical compressed-history rows**
(compression ratio 2). Its physical key allocation holds 73,728 rows, or 18 MiB
of FP16 keys; the initial pack visits that whole allocation.

The standalone replay of the original scorer matches all captured scores
bit-for-bit. Original query transport through FP16 is exact for all 4,096 query
elements. The following timings include packing, approximate scan, both
selection stages, original-score reranking, graph dispatch and synchronization.
They are warmed component medians, not whole-model rates or cold-DRAM bandwidth
measurements.

| Path / exact-rerank shortlist | Median complete pipeline | Reference top-512 entries recovered |
| --- | ---: | ---: |
| Original WMMA scoring + top-512 | **0.242 ms** | 512/512 (100%) |
| Binary → 2,048 candidates | 0.315 ms | 287/512 (56.05%) |
| Binary → 4,096 candidates | 0.343 ms | 335/512 (65.43%) |
| Binary → 8,192 candidates | 0.382 ms | 413/512 (80.66%) |
| Binary → 16,384 candidates | **0.460 ms** | **500/512 (97.66%)** |
| Binary → all 32,868 candidates | 0.563 ms | 512/512 (100%) |

Set recall and tie-aware recall coincide for this capture. The full shortlist
is a correctness control for the reranking path, not a proposed optimization.
A single query's 97.66% selection recall does **not** establish 97.66% model quality
or 99% next-token agreement. There is no teacher-forced whole-model token-agreement
measurement for this new indexer mode in this report. The earlier attention-mask
study is a different intervention and must not be used as its quality result.

## Why the binary representation did not provide a pipeline win

A short kernel trace of the 16K-shortlist case gives this diagnostic breakdown:

| Component | Approximate median GPU time |
| --- | ---: |
| Pack original physical keys | 0.036 ms |
| Binary WMMA scan | 0.155 ms |
| Original-score rerank of 16K candidates | 0.122 ms |
| Radix selection stages combined | 0.053 ms |
| Eligibility/ID setup, mapping and publication | 0.006 ms |
| Inter-kernel gaps in instrumented span | 0.050 ms |

The instrumented kernel sum is about 0.369 ms and its span about 0.420 ms.
Component medians are rounded and need not sum exactly. Profiling perturbs timing;
the unprofiled 0.460-ms result above remains the headline. The original full scorer
alone takes about **0.199 ms** in the unprofiled replay. A cheaper approximate
scan is insufficient when the large shortlist adds another substantial matrix
operation and two selection stages.

Vocabulary lookup and this indexer have different shapes. The vocabulary scan
compares one query with 5,120-dimensional rows. Here, 32 heads score short
128-dimensional keys, allowing the existing scorer to reuse keys with matrix
instructions. Reducing key precision does not automatically improve that already
reused computation. Furthermore, this first implementation still reads the
original physical key allocation for packing on every call.

Simply removing the measured 0.045-ms standalone packing cost would leave
roughly 0.415 ms in this fixture, still above the original 0.242-ms pipeline.
Persistent packing alone therefore would not close the observed gap.

## Full-server 64K comparison

Both trials completed a cold **65,536-token** prompt with 128 committed outputs,
then a continued request with **65,663 cached tokens**, nine new prompt tokens
and 64 outputs. Both used MTP, binary vocabulary lookup, the normal adaptive
expert policy, 32 CPU threads, two configured slots and one active request.
Neither timed request used a GPU profiler. No heavy build or other GPU job
ran concurrently. Each trial shut down cleanly under gdb; readiness and completion snapshots
reported zero process swap.

| Indexer mode | Complete cold prefill | Cold decode | Continued decode | MTP acceptance, cold / continued |
| --- | ---: | ---: | ---: | ---: |
| Original exact | **490.83 TPS / 133.521 s** | **11.20 TPS** | **10.69 TPS** | **0.670 / 0.622** |
| Binary, 16K shortlist | **495.65 TPS / 132.222 s** | **12.12 TPS** | **12.98 TPS** | **0.775 / 0.864** |

The binary run observed at least **1,071 executed binary scorer calls** and
retained exact candidate-block producer work. These are periodically logged
lower bounds, not final kernel counts. The feature was actually executed;
this was not an all-exact fallback trial.

The observed cold/continued decode rates rose **8.3% / 21.4%**, while prefill
rose **1.0%**. **These single trials do not demonstrate a faster indexer kernel.**
The generated text diverged, speculative acceptance changed substantially and
normal adaptive residency remained active. More accepted outputs per speculative
round can improve whole-server TPS despite a slower individual operation.
Wide prefill is still exact, so its small difference is not evidence of a wide
prefill binary-scoring acceleration. An eligible one-token tail can use the new
path; this does not make the wide batches approximate.

The headline rates follow existing HTTP accounting, including the first output
produced by prefill. Counting only subsequent decoded outputs gives:

| Mode | Cold post-prefill output rate | Continued post-prefill output rate |
| --- | ---: | ---: |
| Original exact | 11.11 TPS | 10.53 TPS |
| Binary, 16K shortlist | 12.03 TPS | 12.78 TPS |

At the binary trial's measured rates, 750 TPS prefill still needs **1.51×**
throughput, and 20 TPS post-prefill decode needs **1.66×** cold / **1.57×**
continued. The strict 500 TPS full-prefill floor was not reached. These are
updated throughput comparisons, not revised per-component budgets from a new
whole-model trace.

The prior matrix-only run (499.09 prefill / 10.06 cold / 10.67 continued TPS)
predates binary vocabulary decode integration. It is historical context, not
the matched indexer control above. Do not attribute the difference from that
older run entirely to this indexer experiment.

## Qualification and evidence

Four CPU fixtures passed, covering graph metadata/sizing, binary vocabulary,
prefix state and bounded sampling. The Python suite passed **131 tests**, with
13 optional tests skipped. GPU fixtures cover mapped invalid rows, visibility
masks, candidate blocks and multiple query columns. The full-shortlist controls
pass. An independent read-only audit found no blocking correctness issue.

The exact control uses native commit `4f76c59`; the final binary trial uses
`a57de12`. The intervening native changes replace the new approximate scan and
remove its dead prototype workspace. The original scorer's arithmetic is retained;
its replay remains bit-exact with the control capture. Full executable/library
hashes and effective environments are recorded for both runs.

Machine-local receipts and captures:

* `~/.cache/ds41-runs/indexer64k-exact/`
* `~/.cache/ds41-runs/indexer64k-binary16384/`
* `~/.cache/ds41-runs/indexer64k-real-capture/`

Committed lab measurements and reproduction code:
`~/llm-lab/records/indexer-binary-20261022/` and
`~/llm-lab/experiments/indexer-binary/`. Small engine-side measurement summaries are retained in
full-server receipts (archived: `docs/measurements/indexer64k-20261022.json`),
real-input replay (archived: `docs/measurements/indexer-real64k-wmma-final.json`) and
component profile (archived: `docs/measurements/indexer-real64k-wmma-profile.json`).

## What would be worth considering next

This implementation is useful as a measured experiment, not as a recommended
replacement for the original indexer. A future change needs both a smaller,
higher-recall shortlist and a lower total cost. Possibilities include a richer
key encoding than one bit, or avoiding the full scan through a retrieval index.
Another distinct opportunity is to score only the already-selected candidate
blocks rather than scoring all history before masking them. That could preserve
the original model's selection exactly and does not depend on binary similarity.
None of those additional changes was implemented in this bounded investigation.
