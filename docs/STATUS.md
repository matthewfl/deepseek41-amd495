# Current state

Updated 2026-10-21. The intended system is described in [design.md](design.md).
This is a current review, not a chronological work log; earlier details remain
in Git. Component correctness and full-model qualification are distinguished below.

## Current qualification boundary

- **64K throughput targets achieved in the tested configuration:** current
  product code `e7dd64b`, with diagnostic `bfb901a` changing only the execution
  allowance from 16 to 12 GiB, completed a completely uncached 65,536-token
  prompt and all 256 outputs at **510.325 prefill TPS / 10.368 decode TPS**.
  Prefill took 128.420 s; decode took 24.691 s. MTP acceptance was 0.7670.
  All 7,680 baseline groups remained resident, with **zero demand loads,
  zero waits and zero swap**. The generated text exactly matched the prior
  12 GiB run. Decode improved **32.75%** over 7.810 TPS; the prior prefill was
  518.413 TPS. Both runs use one active request with concurrency 2 configured,
  context limit 73,728, chunk 8,192 and 32 threads. Main experts remain
  IQ2_XXS gate/up plus Q2_K down; no optional native FP4 upgrades were
  resident. Other tensors retain the official-preserving BF16/FP8 policy and
  native MTP; canonical compressed KV remains F16. No
  instrumented timing overlay was loaded in the new performance run.
  The following fresh 112/40 request completed at **14.928 decode TPS**,
  with healthy readiness and no demand or swap. The 1K/32 smoke measured
  184.196 prefill / 12.343 decode TPS.
  A subsequent 65,800-token continuation generated all 128 outputs at
  **9.630 decode TPS**, acceptance 0.6786. It reused 65,535 prompt tokens but
  recomputed 265 tokens in 28.723 s. Thus the cold benchmark clears both goals,
  while the continued workload remains below the decode target. That
  benchmark binary discarded generated KV on retirement and published prompt
  checkpoints only; the completion-prefix fix below now has component
  qualification with consumed/delivered-token validation. Evidence: `continued-64k-128.json`.
  Evidence: `~/.cache/ds41-runs/paged-wmma/mtp-prefix-commit/`
  (`cold-64k-256.json`, matching metrics, `post-64k-short.json`,
  `build-evidence.json`, `server-gdb.log`). Binary SHA256:
  `f5e56d44053fc94b6f5df7d34213430aad64d8990b427b26de30c972020517d5`.
  This is a measured performance milestone, **not completion of the design**:
  the smaller allowance remains diagnostic rather than a universally sized
  production policy; generated-token KV reuse, full adaptive restart/recovery,
  optional-before-baseline pressure ordering and broader quality qualification
  still have their separate outstanding evidence. See
  [execution-workspace-sizing.md](execution-workspace-sizing.md).
- **Generated KV reuse:** `312ad2d` adds completion-prefix capture to the
  paged HTTP scheduler using the existing cache transaction and engine-owned
  snapshot machinery. Only the exact consumed prefix matching delivered token
  IDs is eligible; the pending token is excluded. Stop/truncation, replacement,
  cancellation, disconnected clients and image requests are conservatively
  excluded when unsafe. The bounded engine fixture passes exact restored KV,
  feature, position and next-token comparisons against cold q1 execution;
  baseline/wide/WMMA controls also passed (four GPU checks in 14.38 s under GDB).
  The focused CPU eligibility test passes. Actual HTTP continuation reuse is
  still pending the next full-model load. Evidence:
  `~/.cache/ds41-runs/completion-kv-gpu-312ad2d/`.
- **Wider-width investigation:** three actual native-MXFP8 projection shapes
  with synthetic weights were measured under the same production TLS overrides
  and executor defaults. All 12 q2–5 results were bit-exact to q1. Combined
  per-layer burst time was q3 = 0.600 ms, q4 = 1.044 ms and q5 = 1.575 ms; production q5
  uses 4+1 columns. This does not support blindly raising the cap from 3.
  The earlier run without production TLS is preserved separately and is not
  serving-qualified. Evidence: `~/.cache/ds41-runs/projection-qwidth/`.
- **q4 projection scheduling:** `99c86bb` changes native-MXFP8 loop unrolling
  only for q4 on gfx1151. Under production executor overrides, the three-shape
  combined q4 burst fell from 1.044 to 0.630 ms (about 40%); q5, which uses 4+1
  columns, fell from 1.575 to 1.178 ms. All 12 q2–5 comparisons remain bit-exact
  to ordinary q1. Completion, wide, WMMA and mixed-FFN engine fixtures passed
  under GDB. This is an operator improvement, not a measured server TPS gain.
  The next model run uses the existing q4 cap and completion-prefix reuse.
  Evidence: `~/.cache/ds41-runs/guarded-q4-gpu-99c86bb/`.
- **Accepted-prefix commit:** `c2e9a80` replaces rejected-prefix target
  replay with admitted per-prefix numerical state images. Tiny GPU tests caught
  two integration errors before any model run: binding before graph reset
  (`5ea7b39`) and keeping rejected observation effects. `e7dd64b` fixes the
  latter with per-prefix route/sample journal images captured inside the
  existing row-capture kernel. Partial commit restores the accepted image;
  zero acceptance/cancellation restores the original journal. No accepted FFN
  is rerun. Journal images use q1 cadence and record replacement semantics.
  The coherent native rebuild passed all eight selected GPU fixtures under
  GDB, including q2–5/every retained prefix, an independent ordinary-q1
  byte-exact journal oracle, the synthetic 64K ratios 2/128 boundary, exact
  baseline/wide/WMMA engine controls and session ownership. The synthetic 64K
  one-row partial commit measured 0.130 ms; this is a component result, not
  server throughput. Three focused CPU geometry/rollback/width checks passed.
  Evidence: `~/.cache/ds41-runs/prefix-commit-gpu-e7dd64b/`.
  The completed full-model qualification is recorded above.
- **Single-stream performance:** an older official-artifact build completed cold
  64K at **512.28 prefill TPS / 10.753 decode TPS**, with all 256 outputs.
- **Earlier paged performance:** production mapped WMMA with per-lane eligibility
  completed cold 64K/256 at **494.64 prefill / 8.312 decode TPS**. All outputs
  completed; both targets remain unmet. Earlier mapped scalar measured
  483.57 / 5.469, so WMMA improved full decode by about 52%.
- **Mapped WMMA qualification:** production-default operator tests passed all 32
  numerical cases. The rebuilt engine passed baseline, bulk, LRU, lifecycle,
  long-to-short transition and wide speculative-verification fixtures. A
  per-lane eligibility fix prevents another request's history length from
  changing a sequence's attention arithmetic; exact token/KV/feature/sample
  comparisons pass without relaxed tolerances.
- **Resolved lifecycle failure:** immediately after the single cold 64K/256
  run, a fresh 112-token/40-output request triggered HIP illegal memory access
  in paged graph execution. Thus synthetic transition tests do not qualify the
  actual model/Engram path. Evidence is in
  `~/.cache/ds41-runs/paged-wmma/server/` (`cold-64k-256.json`,
  `post-64k-short.json`, `server-gdb.log`, source and binary/library hashes).
  That process was stopped and its subsequent two-stream checks were skipped;
  the fixed-build qualification below supersedes this failure.
- **Lifecycle root cause and fix:** marker-gated per-operation synchronization
  isolated the current-build fault to raw-KV `GET_ROWS`, before its current-row
  `SET_ROWS`. The reserved placeholder index was unwritten and could retain an
  old compressed-history index when graph upload storage was reused. Commit
  `27506d1` initializes reserved raw/empty-compressed/indexer dummy entries on
  every upload, without clearing the full history again. The old behavior fails
  a poisoned-buffer regression; fixed CPU and actual GPU gather-before-overwrite
  tests pass, as does the mapped-to-legacy transition. The normal full-model
  rerun in `paged-wmma/initialized-gathers/` completed cold 64K/256 at
  **469.10 prefill / 8.239 decode TPS**, then the previously failing fresh
  112-token/40-output request completed at 12.207 decode TPS. Both the single-long reproduction and the two-long/continuation/fresh-short
  lifecycle now pass on the fixed build.
  Both throughput targets remain unmet on this build.
- **Full-resident MTP diagnostic:** `fb7d77c` (12 GiB execution-cache allowance,
  otherwise current product fixes) completed cold 65,536/256 at
  **518.41 prefill / 7.810 decode TPS**, acceptance 0.698. All baseline groups
  remained resident, with zero expert demand loads/waits and zero swap. The
  following fresh 112/40 request completed at 12.070 decode TPS. This clears
  the prefill target for this diagnostic profile, not the decode target or the
  complete goal. Cold verification averaged approximately 214 ms per burst
  plus 56 ms of rejected-prefix apply/replay; eliminating expert I/O exposed
  those compute costs. Evidence: `paged-wmma/mtp-cache-12g/`.
  A normal 128-output continuation reused 65,535 prefix tokens and measured
  **7.611 decode TPS**, acceptance 0.683. Its 265-token suffix took 28.745 s:
  continued suffix prefill still uses the token-wise gathered path. This is a
  separate latency limitation, not cold-prefill throughput.
- **Decode operator profile:** a bounded eight-output continued request at 64K
  captured source/output shapes and event timings. Separating its 137-token
  suffix prefill at the speculative-loop start leaves 232 ms of matrix
  multiplication, 149 ms of attention, 116 ms of adaptive expert FFN and
  27 ms of indexer scoring. This short sample accepted every proposal and is
  not representative of the normal rejection rate. Per-node synchronization
  perturbs dispatch; these are diagnostic component totals, not a throughput
  benchmark. The next substantial change targets accepted-prefix replay after
  rejection, with exact synthetic cache/state proofs before another model run.
  Evidence: `paged-wmma/mtp-cache-12g/profile-64k-8.{scope,phases}.json`;
  the normal continuation is `continued-64k-128.json`.
- **Concurrent AR and lifecycle:** the fixed build completed two cold
  65,550-token requests in 273.94 seconds, then both continuations in 7.26
  seconds. Each continuation reused 65,549 tokens and computed only a
  32-token suffix. Both runtime and private-marker isolation screens passed;
  two simultaneous decoders were observed on continuation. A subsequent fresh
  112-token/32-output request completed. Readiness remained healthy, active
  requests returned to zero, and process swap stayed zero. Early EOS in marker
  requests leaves fixed-length concurrent decode throughput unqualified.
  Evidence: `paged-wmma/initialized-gathers/pair-64k`,
  `pair-64k-continued`, `post-pair-short.json`, `post-lifecycle-metrics.json`.
- **MTP:** normal two-stream startup, short requests and continued MTP now
  pass after `658a2b3` stopped legacy defaults from enabling a kernel which
  paged validation correctly rejects. The 1K/32 smoke completed with 85%
  acceptance but only 23.74 prefill / 5.934 decode TPS. Its demand path loaded
  25.3 GB and waited 39.8 seconds, mainly during prefill. Both 1K marker
  requests and both continuations passed actual speculation, isolation and
  prefix-reuse checks; early EOS does not qualify fixed-length decode.
  The two-stream cold phase loaded about 114 GB cumulatively. No current
  64K MTP speed claim is made from this memory-thrashing setup.
- **Learning:** the fixed build completed a 32-request observed-input cohort
  plus one owner-publication probe. Expert 0/237 improved current held-out NMSE
  0.128595→0.115883 and older held-out NMSE 0.100342→0.084892; candidate
  `a7043033…` was persisted and selected by the live owner. Strict reuse of IDs
  from a different prior process remains inconclusive; remaining idle observation
  was operator-stopped and recorded separately, not counted as successful restart
  qualification.
  A second 32-request cohort in the distinct full-resident MTP process
  observed sampling but no numerical evaluation, candidate acceptance,
  publication or prior-artifact revalidation. The idle workers reported
  insufficient held-out cohort support. Observation was deliberately stopped
  after traffic, rather than waiting out the remaining idle deadline;
  `learning-operator-stop.json` explains the injected observer alarm. The
  qualifier's `request_timeout` label is not a server request timeout.
  All 32 requests completed; strict cold reuse remains inconclusive. Evidence:
  `paged-wmma/mtp-cache-12g/learning-cold-reuse.json`.
- **Rollback:** full-model HTTP rollback of expert 0/237 completed durably in
  1.02 seconds, restoring the recorded baseline target and advancing owner
  version 1→2. The drained server then shut down normally (GDB exit 0).
- **Pressure:** real delegated user-service tests observed moderate reserve-only
  and severe decisions, restored `memory.high=max`, and completed a post-restore
  request with baseline holes: 19 groups / 378 MB demand-loaded, 16 waits
  totaling 0.575 seconds, healthy output and zero swap. Aggregate holes did not
  increase, and extra optional retirement was not observed during idle pressure.
  Commit `eec4806` fixes the idle-owner guard that blocked reclamation with
  incomplete baseline coverage. A real GPU regression released optional
  physical charge 106,496→0 bytes using idle ticks only. Full-model pressure
  acceptance of this fix remains pending.
  Quiet recovery was not established in the bounded 20-second observation.
  On the full-resident 12 GiB MTP diagnostic, a new 10-second moderate
  constraint plus 45-second recovery observation preserved all baseline groups,
  with zero demand loads and zero swap. No optional versions were resident, so
  this run cannot demonstrate optional retirement. Quiet recovery remained
  false because the unconstrained sample was already reserve-only: approximately
  15.06 GB available versus 15.37 GB required unallocated reserve, including
  6.78 GB of promised workspace. This is not evidence of a stuck kernel limit;
  `memory.high` was restored to `max`. Evidence:
  `paged-wmma/mtp-cache-12g/pressure-moderate.json`.
  A subsequent five-second severe constraint, explicit post-restore request,
  and 45-second recovery observed baseline holes, 31 worker-loaded groups
  (617 MB), and 27 waits totaling 1.014 s. The request completed, health remained
  ready, quiet recovery was observed, and swap stayed zero. No optional versions
  were resident, so this still does not establish optional-before-baseline
  retirement ordering. The native server then drained and exited normally
  (unit result SUCCESS/0). Evidence: `pressure-severe.json` and
  `final-metrics.json` in the same run directory.
- The CPU workflow was rerun at `815b3a4`: **56/56** registered tests passed
  in 6.46 seconds. Subsequent
  focused configuration and upload tests also passed. The coherent `72c08a5`
  build passed all six selected GPU regressions with actual executor defaults,
  including exact baseline/wide/WMMA engine controls, MTP session ownership,
  idle reclamation and the new expert-batching oracle.

The confidence width controller now periodically probes one wider supported
width (`21dd3d7`). Previously an early bad depth estimate could suppress that
width indefinitely because it never received new outcomes. A deterministic CPU
regression fails on the old implementation and passes on the fix, including
low/high acceptance, stale calibration and context-bucket isolation. With the
measured 173/212 ms q2/q3 costs and modeled 68% independent acceptance, utility
improved 3.44% and reached 99.18% of the expected best rate. This is policy
correctness evidence, not an observed server speedup; the loaded diagnostic
binary predates this change.

Single-slot adaptive MTP now uses one multirow expert FFN per layer instead of
one per proposed token (`72c08a5`). All 24 actual-dimension native/compact/mixed
operator cases were bit-identical to independent q1 evaluation, with correct
route counters and retained sample identities. Compact/mixed q3–5 operator
speedups were approximately 1.19–1.32×; this is not an end-to-end TPS claim.
A separate diagnostic branch (`fb7d77c`) reduces execution-cache capacity from
16 to 12 GiB with the same hard pool bounds and 8 GiB host reserve. Startup
admits full baseline plus MTP on this machine. Its full-model run now demonstrates full residency and 518.41 prefill TPS,
but only 7.810 decode TPS; the smaller allowance is not a production default
or a universal shape bound.

## Implemented system

| Area | Implemented behavior | Qualification still needed |
| --- | --- | --- |
| Standalone serving | One project owns checkpoint preparation, native/GGML execution and HTTP serving; manual launch scripts do not auto-start it. Strict framing, streaming metadata, cancellation, worker exception safety and shutdown are tested. | Current-build long-context HTTP acceptance. |
| Preparation and precision | Official BF16 and FP8 values/scales are preserved through supported native layouts. Compact baseline uses IQ2_XXS gate/up and Q2_K down; native FP4 upgrades retain original scales. Engram stays on NVMe. | Broad full-model quality and additional compact tiers. |
| Adaptive experts | Every routed expert uses its best loaded representation. Background loading and per-invocation leases protect replacements. Under extreme pressure missing baseline groups demand-load rather than rejecting otherwise valid requests. No per-sequence expert-version roster is retained. | Full-model pressure latency, eviction and coverage recovery. |
| Memory ownership | Persistent inference payloads use admitted pinned/native owners. Linux available memory, PSI and cgroup signals drive optional allowance; optional work retires before mandatory inference. Startup derives concurrent/MTP ownership from actual geometry and draft metadata. | Controlled host-pressure acceptance and recovery without swapping. |
| KV and prefix reuse | Serial continuation retains a live alias. Paged prefixes share complete compressed pages, copy a private partial page and snapshot bounded raw/compressor/indexer/Engram state. Expert upgrades do not rewrite KV. | Passed two-stream 64K continuation; broader reuse and MTP remain pending. |
| Cold prefill | Shared dependency-cone planning reduces redundant FFN rows. Bulk checkpoint/resume preserves bounded state and target-feature tails without token-wise processing of a long cold suffix. | Current-build concurrent performance. Very long restored suffixes still use gathered prefill. |
| MTP | One owning DSpark numerical loop serves dense and paged targets. Per-slot sessions, bounded bursts, private touched pages, rollback/replay, fair scheduling, sampled/greedy payload admission and final-q1 handoff are implemented. | Full-model normal-launch concurrency, cache reuse and useful speed. |
| Idle learning | Accepted activation samples feed per-expert current/older held-outs, refinement, authenticated persistence, fresh revalidation and owner-boundary publication. Request-aware bounded retention prevents record-volume churn. | Real current/older held-out improvement and publication passed; cold-process candidate reuse and long-run adaptation quality remain unqualified. |
| Rollback | Loopback-only admin API queues asynchronous previous-version restoration. Expected-version checks, durable intent/commit/abort, retry and native-overlay preservation are implemented. | Cold rollback recovery remains unqualified. |

## Current paged decode performance

Both paged runs below used the official-preserving main artifact, one active
strict-AR request, concurrency configured to two, context limit 73,728, chunk
8,192, and all 256 outputs after a cold 65,536-token prompt. Both ran under GDB
without launch blocking; these are distinct from the older dense path below.

| Native build | Prefill time / TPS | Decode time / TPS |
| --- | ---: | ---: |
| `75d64f3`, gathered history | 129.4552 s / 506.24 | 83.4929 s / 3.066 |
| `a49be12`, mapped history | 135.5247 s / 483.57 | 46.8115 s / 5.469 |

The new decode rate improves about 78%, but still needs roughly 1.83× to reach
10 TPS. Its following fresh 112-token/40-output request completed at 12.043 TPS.
No GPU fault occurred in this single-long-context lifecycle. The two-long-context
crash sequence remains unqualified on the mapped build. The drained server has
been stopped deliberately to allow small kernel diagnostics.

Evidence is `official-integrated/short-gdb/cold-64k-256.json` and
`paged-history-mapped/server/{cold-64k-256.json,post-64k-short.json,build-evidence.json,post-benchmark-metrics.json}`.

Source comparison identifies full compressed-history F32 gathering, concatenation
and recasting before bounded selected attention. At 64K, minimum avoidable history
traffic is approximately 12.7 GiB per token across the layers, before useful
selected attention. Per-step logs show roughly 210–222 ms compute and 22–24 ms
build/upload in steady steps. Removing CPU overhead alone cannot reach the target.
The direct physical-row-map path is now implemented, using the existing indexer
and segmented-attention kernels with canonical F16 compressed cache and F32
raw/current rows. The fragmented 32K/64K GPU oracle passes exact top-k and
bit-identical attention, including actual append writes. At 64K its isolated
history pipeline improves 1.24–1.25×; this excludes the rest of the layer/model.
See [paged-history-mapped.md](paged-history-mapped.md) for phase timings and scope.

The coherent `a49be12` native build passes baseline, bulk/MTP, 2 GiB LRU, real
draft reload and long-to-short engine GPU profiles under GDB, plus the linked
HTTP and incremental SSE CPU tests. A wider bulk/MTP fixture now also proves
actual verification widths 2..5 with exact tokens, KV, features and samples.
Its initial comparison used different bulk checkpoint partitions; aligning both
executions resolved that fixture mismatch without changing production code.

The next diagnostic reuses the existing DS4 streaming WMMA attention kernel at
q1. It rounds Q and softmax weights to F16, with F32 accumulation; this is an
explicit precision/performance experiment, not a bit-exact replacement or an
enabled production default. It must earn a useful speedup and numerical acceptance
before another full-model run.

## Measured single-stream performance

All rows below use the official-preserving prepared main artifact, one strict-AR
stream, 65,536 uncached prompt tokens and all 256 requested output tokens.
Maximum context was 73,728, chunks were 8,192, and preparation was paused.
These are historical build-scoped measurements, not measurements of `75d64f3`.

| Native revision / change | Prefill time | Prefill TPS | Decode time | Decode TPS |
| --- | ---: | ---: | ---: | ---: |
| `4225988`, initial native path | 298.8567 s | 219.29 | 22.6637 s | 11.296 |
| `6406ef2`, bounded packing / BF16 result | 143.8545 s | 455.57 | 22.5663 s | 11.344 |
| `a626c1a`, native MXFP8 Engram result | 127.9303 s | **512.28** | 23.8072 s | **10.753** |

The last build also reused 65,791 cached tokens, prefilled nine new tokens and
completed 128 outputs at 10.896 TPS with 1.469-second client TTFT. This qualifies
that serial continuation path, not a new cold-prefill rate or concurrent reuse.
Coherent output was observed; this is not a broad model-quality evaluation.

The wide MXFP8 path preserves stored codes/scales and F32 accumulation, rounds
wide results to BF16 and restores F32 graph storage. Narrow decode and explicit
F32 requests retain their previous paths. Grouped activation packing is bounded
per matrix rather than allocating the former 1 GiB pack. Engram enables this
result path only for native MXFP8; other codecs keep their precision safeguard.
Independent rounded-projection/full-Engram oracles pass. The legacy import's
~523/11 TPS measurements used different F16/Q8 encodings and are not matched
precision controls.

## Concurrent AR and cache-bank correction

The completed `peer-retirement-fixed` cold pair used 65,550 tokens per stream.
Both recalled their own private marker. Prefill latencies were 138.10 and
296.45 seconds; the latter includes waiting behind staged work and is not an
isolated compute rate. Both ended at 13 outputs, so 3.34/4.74 reported decode
TPS are incomplete samples. A fenced handoff released 6,519,230,464 bytes of
reproducible peer graph ownership without increasing bank capacity.

Immediate continuation failed a 651,046,912-byte graph-buffer reservation.
Native free-memory heuristics missed retained graph arenas mapped into locked
host memory. A subsequent short learning request could not allocate staging.
The server remained unpoisoned with zero process swap and was stopped normally;
that run qualifies neither continuation nor learning/restart recovery.

The correction admits each gathered graph's metadata, exact native arena and
numeric-upload growth against the actual mandatory bank, evicting least-used
reproducible graphs while excluding the current graph. Eviction fences owners
and invalidates native graph registrations before freeing metadata. Upload
replacement accounts for overlapping old/new owners. It does not enlarge the
bank or introduce pageable fallback.

The constrained **2 GiB** GPU test now passes **43 changing rounds**, with exact
two-slot tokens, KV, features and learning samples against isolated q1 execution.
Peak bank ownership is 2,147,454,976 bytes. Actual host-metadata and native-arena
evictions occur; this closes the reproduced component failure, not full-model
acceptance. The `bank-lru-fixed` full-model rerun now passes that boundary: both cold
65,550-token prompts and their immediate continuations recalled only their own
markers. Each continuation reused 65,549 tokens and computed 33 new tokens.
Cold pair wall time was 293.15 seconds; continuation pair was 27.19 seconds.
Cold replies ended after 13 outputs and continued replies after 10 outputs, so
neither is a complete decode performance sample. The first cold request reported
480.58 prefill TPS; the second's 228.30 TPS includes staged waiting. Continued
prefill latency was about 20.21 seconds and decode latency 6.79 seconds per
stream: cache reuse is correct, but this is not a competitive concurrent latency
result. It does not replace the older qualified single-stream target result.

The same process subsequently started a fresh 112-token learning request, retired
peer graph ownership at bulk begin, and decoded approximately 24 q1 steps before
HIP synchronization reported an illegal memory access. The process aborted with
exit 134; no core payload was retained. The client correctly rejected the
incomplete SSE stream and recorded zero completed learning requests. This is an
unresolved correctness failure, not a successful learning or restart test.
Evidence is retained in `bank-lru-fixed/{server.log,learning-before-restart.json}`;
a small long-to-short cache/graph lifecycle reproduction is the next step.

## MTP component proof and remaining scope

Normal launch now supports local text-only paged MTP for 2..4 streams with a
metadata-derived startup reservation. Vision, distributed/split execution,
request-scoped draft residency and unrelated unqualified borrowers remain
rejected. No debug flag or fabricated workspace grant enables this path.

Actual random-model GPU tests cover bulk prefill into MTP, two capture layers,
prefix restore, accepted/rejected drafts, varying burst caps, q1 fallback,
cancellation, retirement/slot reuse and other-slot isolation. Twelve engine
profiles include greedy, exact temperature/top-k-1 comparisons and nondegenerate
top-k-8 lifecycle checks; the latter do not claim identical stochastic streams.
The actual GPU lifecycle fixture also refuses draft unload while a real engine
slot is active, preserving its owner, KV and page table. After draining, it parks
the draft and reloads a complete temporary GGUF through the production loader.
MTP continuation from a retained prefix then matches isolated q1 tokens, KV,
features and learning bytes. This qualifies the synthetic component lifecycle;
it does not prove official-artifact full-model reload or startup admission.

Bounded public sessions finish with valid logits/features/position after consuming
the already-emitted pending token, without emitting another output. Their exact
comparison and provider retirement pass. The bounded sampler's CPU oracle checks
64 combinations with heap allocation forbidden during bounded construction.

Earlier full-model serial MTP completed 64K/256 at 243.47 prefill / 5.764 decode
TPS with 0.7268 acceptance. Its continuation restarted prefill and was cancelled.
Final-q1 cache handoff has since been repaired and component-qualified; neither
that repair nor concurrent MTP has current full-model performance acceptance.
Paged and dense attention also have legitimate transient/stored-KV rounding
differences: exact paged-vs-sequential-paged tests do not prove broad cross-path
or full-model quality equivalence.

## Current crash and learning follow-up

The same native binary is now running under GDB in `official-integrated/short-gdb/`.
It completed 32 varied short requests without a GPU fault, then passed a cold
concurrent 1K pair, both continuations, and a fresh 112-token/40-output request.
The earlier post-64K crash remains unresolved; these short tests do not reproduce
or disprove it. A subsequent single cold 64K/256 request completed without a fault (performance
above). The original two-long-context history was retried under GDB: both cold requests
and both continuations passed, then the same fresh short request again failed
near the 24-entry replacement boundary. The all-thread trace places the error
at graph-compute synchronization in the scheduler; sampling and registry workers
were waiting. Native HIP graph capture is disabled in this build, and focused
reader/registry audits found no concrete lifetime defect. The old-path crash is
reproduced, not resolved. The mapped build still needs full lifecycle acceptance.

The restart-learning cohort is **inconclusive**, not passed. Its 32 requests
completed, but every retained calibration bank had fewer than two independent
validation requests. Sample-bank replacement had discarded scarce held-outs
before a usable cohort formed. With no eligible bank, remaining idle waiting
could not help; the qualifier was stopped early with an explicit operator alarm.
Its `request_timeout` label is explained by `learning-operator-stop.json` and is
not a server request timeout. A bounded retention-policy correction is committed: banks containing held-outs
retain them through the existing eight-request popularity horizon. Eight banks,
24 records per bank, expiry, 32-request tenure fairness and the quality gate remain
bounded. The realistic competing-expert CPU regression fails with the old policy
and passes with the change. Full-model learning/restart acceptance is still pending.

A separate real HTTP issue is fixed in source: the no-tools SSE emitter previously
withheld at least 21 bytes for unused tool syntax, buffering short answers until
finish. It now retains only possible partial control/stop delimiters. Incremental
three-format, split-delimiter, stop and UTF-8 CPU tests and the existing HTTP
lifecycle test pass. This fix is not yet in the frozen live binary. The base
CPU workflow remains 55/55; the new linked-runtime SSE test is separately qualified.

## Learning and rollback evidence

The official-artifact cohort persisted six refinements and published a compact
version using real activations and separate current/older held-outs. A later
request-retention-fixed run improved layer 1/expert 85 current NMSE from
0.103209396 to 0.0707809323 and older NMSE from 0.117676687 to 0.0912096689,
then persisted, revalidated and published it. Revalidation in the producing
process does **not** establish cold-process reuse.

Authenticated saved payloads pass native decode/bulk arithmetic against independent
CPU decode on synthetic activations. This proves codec/layout execution, not
whole-model quality. Subsequent candidates compare against the current compact
incumbent; stale evaluations lose the version check. Native FP4 overlays remain
independent of the learned compact fallback.

Rollback component tests cover real device-table restoration, preserved native
overlays, stale owner CAS, durable commit retry and uncertain-intent abort before
terminal failure. Restart selection requires authentication and fresh local
revalidation; full historical lineage is not retained across cold restarts.
The strict restart qualifier requires a different verified process identity and
matching resident artifact/generation advance. Full-model success is pending.

## Remaining qualification sequence

1. Reproduce and fix the post-continuation short-request GPU crash with a small
   fixture before another full-model run. Cold/continued AR2 acceptance passed,
   but the complete request lifecycle is not qualified.
2. Qualify normal MTP startup, short two-stream behavior, then bounded long-context
   decode/continuation. Report acceptance and actual committed outputs; do not
   infer speed from acceptance or early EOS.
3. Run varied learning traffic, observe publication, restart, and use the strict
   qualifier to prove preexisting-candidate revalidation and resident reuse.
4. Exercise loopback rollback on the real server, then controlled host pressure
   in the delegated cgroup; verify active-owner safety, demand waits and recovery.

Benchmarks remain capped at ten minutes. Compilation, conversion and tuning may
run longer, but competing preparation is paused during throughput measurements.

## Evidence index

Paths are relative to `~/.cache/ds41-runs/` unless explicitly absolute.

| Evidence | Exact location |
| --- | --- |
| Qualified official single stream | `official-integrated/engram-bf16/{cold-64k.json,continued-64k.json,smoke-1k.json,build-evidence.json,process.json,server-gdb.log}` |
| Completed cold AR2 / failed continuation | `official-integrated/concurrent-admitted/peer-retirement-fixed/` |
| Passed current AR2 cold/continuation | `official-integrated/concurrent-admitted/bank-lru-fixed/{server.toml,server.log,process.json,build-evidence.json}` |
| 43-round bank stress / bulk-to-MTP | `integrated-native-bank-lru/{lru-all-boundaries.log,bulk-all-boundaries.log}` |
| Bounded finish / standard CPU55 | `integrated-native-bank-lru/{bounded-finish.log,public-cpu-check.log,post-ar2-cpu-check.log}` |
| Real draft lifecycle component | `integrated-native-bank-lru/draft-lifecycle.log` |
| Actual engine sampled profiles | `integrated-native-lifetime/{engine.log,sampled-root.log}` |
| Startup and forced peer retirement | `integrated-native-startup/{results.json,forced-stager.log,engine.log,cpu-tests.log}` |
| Official learning / native saved payloads | `official-integrated/learning/{cohort-0.json,final-metrics.json}`; `official-integrated/candidate-native/` |
| Request-aware learning cohort | `official-integrated/concurrent-retry/restart-learning.json` |
| Earlier actual serial MTP | `official-integrated/mtp-stream-metadata/{smoke-1k.json,cold-64k.json,continued-cancelled.json}` |
| Integrated rollback GPU | `/tmp/ds41-rollback-gpu-publication-gdb.log` |

See [concurrent-mtp.md](concurrent-mtp.md), [paged-prefill-cone.md](paged-prefill-cone.md),
[native-dense-dispatch-audit.md](native-dense-dispatch-audit.md) and
[expert-rollback-api.md](expert-rollback-api.md) for focused contracts and limits.
