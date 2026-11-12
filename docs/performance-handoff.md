# Performance work: current status and how to resume

Performance optimization resumed on 10 November 2026. The current target is
1000 aggregate fresh prefill TPS for four 128K streams, with profile-driven
selection of changes. See the active measurement and decision record (archived: `docs/profile-driven-prefill-2026-11-10.md`).
Vision work has been implemented and merged; its manual service configuration
is separate from the four-stream text benchmark.

This handoff preserves earlier results and closed experiments. Detailed receipts
remain in `docs/evidence`.

## What is established

The latest validated untraced result is **569.632 aggregate prefill tokens/s** for
four independent fresh 131072-token streams: 524288 tokens in 920.398 seconds,
with zero cached prompt tokens. A previous run reached 573.333 tokens/s. The
1000 TPS goal remains unmet; it requires roughly 43% less elapsed time than the
latest run. These results use unchanged balanced power, activation precision and
adaptive expert policy. There is no new validated four-stream decode result from
this investigation; the older 64K and 400K qualifications have different workloads.

The maintained execution path includes bounded shared scratch, concurrent-stream
coordination, packed expert FFNs, exact native precision conversions, resident
replay and the qualified compact cached-selector decoder. The last phase was
primarily measurement and rejection of candidates, not new production speedups.
The default configuration has not been changed to enable rejected experiments.

The 10 November profile receipt (archived: `docs/evidence/current-four128k-20261110/README.md`)
is authoritative for the latest component breakdown; the
[previous profile report](current-four-stream-profile.md) preserves earlier attribution. The stage ledger (archived: `docs/prefill-stage-ledger.md`)
records the broader investigation. The November 6 stop record (archived: `docs/status-at-pause-2026-11-06.md`)
preserves the state before repository cleanup; its old worktree paths are historical.

## Where time goes

The completed instrumented server run attributes approximately 34% of HTTP wall
to routed expert matrix kernels, 25% to dense GEMMs and 11% to attention plus
packing/inverse RoPE. Conversions, HC operations, indexing and orchestration
consume the remainder. Instrumentation changed clock and memory-pressure history;
its 502.444 TPS is not a regression against the untraced 569.632 TPS result.

A separate small current-module fixture supplied these measurements:

| BIG expert stage | Duration ms | Useful TFLOP/s | Read request GB | Write request GB |
|---|---:|---:|---:|---:|
| Compact gate/up | 93.827 | 17.94 | 6.1327 | 0.1872 |
| Compact down | 57.899 | 14.53 | 5.6040 | 0.7299 |
| Native gate/up | 33.186 | 13.86 | 4.4522 | 0.0470 |
| Native down | 16.758 | 13.73 | 0.6399 | 0.1992 |

The fixture uses recorded global expert counts and formats, reconstructed token
assignments, synthetic compact weights/inputs and authentic native payloads.
These are separate instrumented BIG kernels, not one timed server request.
Request bytes are GCEA counter-domain bytes, not independently proven physical
DDR traffic. Useful FLOPs, padded issued FLOPs and source logical bytes are
reported separately in the receipts. Never sum bandwidth rates or extrapolate
these fixture rates directly into full-server savings.

## Lessons that should guide the next work

- Launch overhead alone cannot close the gap. In the full trace, most elapsed
  time is already covered by kernel execution. A macro-kernel needs a genuine
  arithmetic or operand-delivery advantage, not merely fewer launches.
- Better occupancy, fewer instructions and fewer read requests have repeatedly
  failed to predict complete-operation wins. Resource and instruction counts
  are diagnostic evidence, not performance results.
- Matrix-row padding is only about 4.75% in the retained full-cohort example.
  Capacity grids include sentinels and wrong-format exits; they are not active
  matrix work and do not reveal a hidden multi-fold arithmetic cost.
- Precision boundaries and complete costs matter. Conversions, expansion,
  gathering, activation, publication and output scattering must be charged.
  A resident expanded-weight GEMM is not the same operation as adaptive serving.
- Related alternatives are not interchangeable. The earlier native vendor
  comparison tested hipBLASLt; it did not close the matching rocBLAS path.
- Small, random-data fixtures make iteration much faster. They still need valid
  routing, nonconstant finite payloads, output checks, guards and owner lifetimes.
  Full-model runs should validate a promising integrated change, not every idea.

## Closed experiments: do not rediscover them

The default IREE Q_B kernel passed numerical checks but measured 11.799 ms versus
rocBLAS at 7.097 ms. Its instruction trace shows long stage frontiers despite
substantial packet prefetch lead; it does not support a simple earlier-prefetch
fix. This specific default is closed, not every possible compiler backend.

The packed native decoder gave only roughly 0–2% mixed complete-FFN gains.
Q2 XOR layout changes, K32 sequential gate/up, producer/consumer double banking,
LDS selector tables, related lossless predecode layouts and several vendor
expansion controls also failed their complete-cost gates. Existing asynchronous
flag and signed-byte-cache notes explain why the current evidence does not
justify another version. HC fusion remains off following its model-screen failure.
Use the ledger and linked receipts before reopening any of these ideas.

## First pending performance experiment

A matched **native gate/up rocBLAS comparison at 1219 rows** is unfinished.
Pure-BF16 controls found rocBLAS faster than hipBLASLt, and current native stages
are slower than compact gate/up. That supports one discriminator, not a forecast.
The test must preserve BF16 operands, F32 accumulation, native input/hidden FP8
rounding and BF16 gate/up output, including expansion and gathering costs.

The host compiled, but no numerical GPU qualification, timing or integration was
performed. Its source is archived at commit `fe0a18ac`, former branch
`bench/current-prep-packet`. Independent ABI/runner review remains unfinished.
The old vendor fixture's native kernel differs from the current module, so it
cannot silently substitute for the baseline. Recovery instructions are in the
cleanup record (archived: `docs/repository-cleanup-2026-11-09.md`).

If performance work resumes:

1. Review the preserved host and finish the one bounded matched comparison.
   Reuse the frozen current module and existing evidence; do not rebuild the model.
2. If the complete operation wins materially, qualify its owner/workspace costs,
   relevant routing cases and numerical quality before integration.
3. Profile the integrated server and repeat the four-fresh-128K workload before
   changing the headline throughput. Preserve precision, power mode and policy.
4. If the control loses, close it and select another change from measured stage
   and instruction evidence. Do not turn its failure into another unconstrained
   tile sweep or assume a theoretical 50 TFLOP/s roof is a deployable engine rate.

The historical pause is superseded by the explicit performance-resume request.
Benchmark jobs still start manually and use the shared GPU lock.

## 10 November discriminators completed

All tests below are terminal; there is no new production runtime optimization
or new untraced headline TPS result.

- Full current-build profile: 524288 fresh tokens, 663893 uniquely correlated
  kernels, 502.444 instrumented TPS; only 4.96% outside recorded kernel union.
- Coherent ROCm 7.14 all-algorithm screen and warm winners: output-B improves
  20.719→24.062 TF/s, other selected roles little/no improvement. Same-trace
  output-B scope limits its conditional system saving to about 0.69%.
- Task-specific 131200-capacity/4096-row sizing completes, but matched adjacent
  observed routing populations gain only 2–9% in the complete routed operator.
  No production capacity/cohort admission extension follows.
- Existing external WMMA load/compute pipeline: correct F32 accumulation and
  canonical BF16 result boundary; complete operation is 1.49% slower than best
  Lt. No tile sweep or Q_B follow-up.
- Expert-local GU→down remains conditional: compulsory hidden roundtrip alone
  is too small; current ATT does not establish substantial repeated DDR misses.
  Existing three-bit/predecoded/native-bit-folding/ring/wave controls are already
  closed; do not rediscover them from their older, weaker receipts.

The user completed the read-only UMC visibility probe: four endpoint MSRs are
readable and zero. The next documented-control response test (archived: `docs/design/umc-response-capability-probe.md`)
is prepared, reviewed and has 14 passing mocked failure/restoration tests.
The user has been notified to run its root command; **GPU tests are held quiet
until that receipt arrives**. No MSR counter programming has been performed by
the agent. A nonzero response is not byte calibration; zero response closes this
route without an undocumented HWCR write. Latest user instruction: use
`~/notify-matthew.sh` when another root action is needed. The 1000-TPS goal
remains active and unmet; do not send a completion notification.

## Counter blocker resolved

The user ran the response command. All16 counters responded; restoration and
write-journal audits pass. See the reviewed receipt (archived: `docs/evidence/umc-response-capability/README.md`).
The prior missing-response blocker is resolved. The next work is to prepare and
qualify one combined GPU known-traffic calibration/current-stage suite; its GPU
code must run unprivileged, even though the counter coordinator needs root.
No physical-bandwidth or new engine-TPS claim follows from response alone.

## Combined counter suite ready

All GPU children have now passed unprivileged GDB/protocol/full numerical
qualification. The reviewed one-command root suite (archived: `docs/evidence/umc-calibrated-profile-plan/README.md`)
combines known-traffic calibration, paired actual expert-storage backings and
current dense graph/GEMM controls. Its frozen plan has six children/25 windows;
all42 CPU tests pass. The user is being notified to run it. GPU work stays quiet
for this invocation; inspect `state/umc-profile-v1.json` and restoration before
any further run. No privileged calibration/stage run has occurred yet.
