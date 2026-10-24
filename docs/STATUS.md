# Current status

Updated 2026-10-24. The standalone DS4.1 features and qualified performance
profile are consolidated on `master`. The fixed four-sequence 64K suite reached
**17.0245 TPS pooled sustained decode / 506.34 TPS pooled prefill**, with every
individual prefill above **503.01 TPS**. The 17/500 goal is met on this suite.
The manual strict MTP launcher selects the measured adaptive B2/qcap3 profile;
launch with `scripts/serve.sh` and stop with Ctrl-C. No autostart is installed.

All four preselected repeated-corpus contexts had exactly 65,536 fresh tokens
and 256 outputs. Decode pools 1020 post-prefill outputs over 59.9136 seconds;
the extra KV-reusing follow-up is separate. Individual decode rates span
16.10–19.17 TPS, and the pooled margin is only 0.14%. Two configured slots with
one active request do not establish concurrent throughput or a universal prompt
rate. Strict verification, exact indexing, normal expert publication, zero swap,
resource bounds, payload hashes and clean shutdown passed the independent
[completion audit](performance/blockwalk-diverse64k-qualified-evidence.md).

The final change builds exact chronological page maps by validated page ranges,
removing repeated integer divisions without caching across COW/rollback. The
previous constructor matches all fields in 3,000 randomized comparisons; CPU
and synthetic 64K GPU fixtures pass. No target/draft weight encoding or quality
policy changed. The earlier **325/325** observed draft-reference screen remains
in the [speculation report](dspark-reference-parity.md); it is not a new broad
quality claim. Results below are historical comparisons for their named builds.

## Optional near-tie speculative acceptance

`[model].speculation_min_probability_ratio` is implemented, with exact greedy
acceptance (`1.0`) as the default. Lower values explicitly permit non-greedy
draft tokens near the target winner's probability; sampled verification keeps
its existing rule. The initial implementation uses full target logits, so extra
acceptance must outweigh that head/readback cost. See the
[near-tie experiment](speculation-near-tie-acceptance.md) for qualification and
limits. This optional experiment does not replace the default rates above.

## Earlier 64K indexer comparison

Both modes include binary vocabulary lookup and MTP, with two configured slots
and one active request. Each completed a cold 65,536-token prompt, 128 outputs,
continued KV reuse (65,663 cached tokens) and another 64 outputs.

| Indexer | Cold prefill | Cold decode | Continued decode | MTP acceptance, cold / continued |
| --- | ---: | ---: | ---: | ---: |
| **Exact (default)** | **490.83 TPS** | **11.20 TPS** | **10.69 TPS** | 0.670 / 0.622 |
| Binary → 16K original-score candidates | 495.65 TPS | 12.12 TPS | 12.98 TPS | 0.775 / 0.864 |

The experimental binary indexer is implemented, but the isolated real-input
pipeline is **slower: 0.460 vs 0.242 ms**, with **500/512 (97.66%)** reference
selections recovered on one captured query. Its higher observed server TPS
accompanies a different output stream and higher speculative acceptance; this
single comparison does not establish a kernel speedup or broad model quality.
Exact remains the default. Both runs ended with zero process swap and clean shutdown.
See [full results and profiling](binary-indexer-results.md) and
[implementation/manual settings](binary-indexer.md).

## Binary vocabulary lookup integration

The engine now prepares a model-lifetime binary vocabulary copy directly from
its BF16 head, selects 1,024 candidates on the GPU and reranks against original
BF16 rows. Eligible greedy prefill and MTP verification lanes use it; full-logit
consumers remain exact. `[model].vocab_lookup = "exact"` disables it. No extra
installation, service or lab artifacts are required.

Native head qualification recovered 551/551 captured reference winners at
0.678 ms median for one query, versus the earlier roughly 5.4 ms exact head.
Short-context HTTP qualification passed greedy MTP decode, continued KV reuse
(41 cached tokens), two concurrent greedy requests and clean shutdown. The
existing adaptive API rejection for sampling/penalties is unchanged. These
results do not requalify 64K throughput or establish universal shortlist recall.
See [implementation and evidence](vocab-lookup.md).

## Earlier matrix-operation follow-up

The current source includes compact expert gate/up fusion, five-column MXFP8
projection scheduling and BF16 vocabulary-head occupancy changes. Component A/B
checks show improvements, but the fresh integrated 64K run measured **499.09 TPS
prefill, 10.06 TPS cold decode and 10.67 TPS continued decode**, with speculative
acceptance **0.580 / 0.630**. Excluding the prefill-produced output gives
**9.977 / 10.504 TPS**. This does not demonstrate an end-to-end improvement or
requalify a strict 500/10 floor. All baseline experts stayed available without
demand waits or process swap; continuation and strict shutdown passed.

See the [profile follow-up](performance-750-20-analysis.md) for workload,
provenance, component results, failed experiments and the changed-acceptance
comparison. Four affected GPU fixtures, six BF16 head probes and 74 CPU checks
pass. The server is stopped. The earlier measurements below remain historical
qualification for their named binary, not measurements of the updated binary.

The profile document now also contains a fresh updated-binary GPU trace,
previous/current component costs and recalculated 750/20 target budgets. That
trace is instrumented evidence, distinct from the untraced rates above.

## Earlier qualification boundary

| Workload | Complete cold 64K prefill | Decode at 64K | Continued decode |
| --- | ---: | ---: | ---: |
| Final implementation qualification | **510.395 TPS** | **11.444 TPS** | **14.316 TPS** |
| Later CPU-sampled profiling control, same binary | **510.363 TPS** | **11.797 TPS** | **14.766 TPS** |

These are one-active-sequence measurements with two serving slots configured,
32 threads, MTP and a 73,728-token context capacity. Internal prefill batches
are 4,096 rows. The cold prompt has 65,536 independently counted tokens and no
cached KV. Each cold sample generates 128 committed outputs; continuation
generates 64 outputs after reusing 65,663 tokens and computing nine more.
Speculative proposals that are rejected are not counted as output.

The final qualification's cold prefill takes 128.4025 seconds. Its decode takes
11.1852 seconds; continuation takes 4.4705 seconds. Reported decode includes the
first output supplied by prefill. Excluding it still gives **11.354 / 14.092 TPS**.
Speculative acceptance is 0.7234 / 0.9524. Rates vary with acceptance and workload;
these figures do not establish the same TPS for each concurrent request.

All seven final cases passed: warmup, cold/continued 64K, cold/continued concurrent
requests, cancellation followed by recovery, and a fresh tail prompt. All 7,680
baseline groups stayed resident, with zero expert demand loads/waits, baseline
reclamation or process swap. Strict shutdown passed and GDB exited normally.
The concurrent screens are functional qualification, separate from the one-active
throughput figures. The server is stopped and launches manually.

The binary's production metadata-reuse change is `a052a2d`; fixture HEAD was
`0218750`. SHA-256:
`632439b81299f2fcc97ae2b23d625818fa649c4ec39b1b9e5d18582123169860`.
Subsequent consolidation and documentation commits do not change its arithmetic.
The final implementation passed 89 CPU checks and the actual reusable-metadata
HIP fixture. No diagnostic memory allowance or reduced host reserve was used.

The [current profile and 750/20 analysis](performance-750-20-analysis.md) explains
component costs and potential future targets. It is analysis only; **750 prefill
and 20 decode TPS are not achieved**. GPU tracing affects timings and acceptance,
so its component times are not uninstrumented production timings.

## Implemented system

| Area | Implemented behavior and qualification |
| --- | --- |
| Standalone preparation and serving | One project owns official-checkpoint preparation, native execution and HTTP. Validated artifacts retain source identity and integrity and can be reused after restart. No sibling checkout or old executable is selected. |
| Expert precision | IQ2_XXS gate/up and Q2_K down provide the compact baseline. Native FP4 overlays are loaded asynchronously; supported nonexpert BF16/FP8 values and scales are preserved. Engram remains on disk with bounded asynchronous readers. |
| Adaptive residency | Each invocation uses its best ready resident expert version. Usage/error/load-cost statistics guide upgrades. Pinned/native owners, per-invocation leases and GPU completion protect replacement and retirement. |
| Linux memory pressure | MemAvailable, PSI and ancestor cgroup limits/events drive automatic residency. Optional versions retire before severe-pressure baseline reclamation. Missing experts demand-load rather than skip computation or reject an otherwise valid request. Separate real-model pressure and demand/recovery screens passed. |
| KV and prefix reuse | Serial/paged continuation retains compatible KV independently of expert versions. Complete pages can be shared; private tails and bounded compressor/indexer/HC/Engram state are restored safely. |
| MTP and concurrency | Immutable draft weights are shared; request state and KV remain private. Bounded rounds, committed-prefix handling, rollback, fair scheduling and cancellation are implemented. Actual cold/continued two-stream behavior and strict shutdown passed. |
| Idle refinement | Real observed activations train/evaluate compact candidates using separate current/older held-outs. Accepted candidates persist, publish atomically and are revalidated after restart. Bounded idle discovery resumes without more traffic. |
| Rollback | Loopback administration queues asynchronous previous-version restoration. Durable intent/commit/abort handling, version checks and quarantine recovery are implemented. One committed cold-process recovery passed. |
| Execution ownership | Producer-derived bounds admit workspaces before allocation. Attention/FFN/Engram reuse serial scratch; attention/large FFN reuse one pinned metadata mapping. Explicit retirement precedes backend/provider teardown. |

## Learning and rollback evidence

An actual observed-input candidate improved current held-out expert NMSE from
0.137134076 to 0.130229382 and older held-out NMSE from 0.116267651 to 0.104117330,
then persisted and published. A separate cold-process qualifier demonstrated
source-authenticated same-ID revalidation and publication. Committed rollback
recovery selected the canonical representation and consumed the durable quarantine
in a distinct process. These are expert-local results, not full-model agreement.

The design's local quality contract is qualified. Broad whole-model quality and
long-run adaptation quality remain unqualified. One combined pressure case has
not established that the severe-reclaim receipt overlaps active execution plus
routed demand waits; separate ordering, active-request completion and demand
recovery evidence exists. Interrupted rollback intents have component tests,
without a matching full-model interrupted-intent run. These limits must remain
separate from the passing claims above.

## Evidence index

Machine-local paths below are relative to `~/.cache/ds41-runs/`. They are evidence,
not source/build dependencies. Each run retains its configuration and provenance.

| Evidence | Location |
| --- | --- |
| Final throughput, seven-case serving lifecycle and strict shutdown | `metadata-reuse/server/{results.json,cold64k.json,continued64k.json,provenance.json,server.toml}` |
| CPU and actual HIP metadata reuse checks | `metadata-reuse/{cpu-tests.log,gpu-fixture.log}` |
| Current CPU control and GPU/API/ROCTx profile | `profile-750-20/{normal,gpu}/`; see the [analysis](performance-750-20-analysis.md) for trace caveats |
| Concurrent/continued behavior, cancellation, Engram worker lifecycle | `feature-engram/server/results.json` |
| Real held-out refinement and publication | `feature-completion/` and `feature-engram/` |
| Cold-process authenticated learned-artifact reuse | `paged-attention-batch/integrated/learning-cold-reuse.json` |
| Committed cold rollback recovery | `paged-attention-batch/cost-persistence/rollback-restart.json` |
| Optional-before-baseline severe reclamation and recovery | `paged-attention-batch/cost-persistence/active-severe-pressure.json` |
| Routed demand loading and completed request with missing experts | `paged-wmma/mtp-cache-12g/pressure-severe.json` |

## Qualification and future changes

Preserve normal expert residency and zero common-case demand waits when changing
execution. Repeat affected correctness, pressure, learning/restart and serving
checks for changes to those paths. Benchmarks are capped at ten minutes; use
synthetic kernel/ownership tests before expensive full-model runs.

Manual configuration is `config/local.toml`; the measured setup enables
`model.mtp = true` and `server.concurrency = 2`. Run `scripts/serve.sh --check`
for schema validation, then `scripts/serve.sh` to start. No autostart is installed.
The goal-achieved notification was delivered through `~/notify-matthew.sh`,
receipt `d836NbUji1Ln`; the profiling report notification is `vXchYZKfNDv6`.

## Historical evidence index

Detailed intermediate measurements, failed screens and superseded plans are in
[the archived qualification history](archive/qualification-history.md).
[The documentation index](README.md) separates current guidance from that history.
