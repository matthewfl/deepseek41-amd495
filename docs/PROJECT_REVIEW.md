# Adaptive DeepSeek runtime: project checkpoint

> Current checkpoint: completed native64K benchmark **175.00 prefill /0.5074 strict decode TPS**.
> Actual prefill-layer and post64Kdecode profiles are now available. See
> [benchmark/profile report and target budgets](CHECKPOINT_BENCHMARK_PROFILE.md).
> Historical results below are retained as evidence, not the latest rates.

This review supersedes optimistic interpretations of individual component results. The requested runtime and performance goal are **not complete**. There is no current full-model result demonstrating that the accumulated changes meet the target. No further optimization or benchmark was started for this review.

## Measured position

| Configuration / scope | Prefill | Decode | What it establishes |
| --- | --- | --- | --- |
| Required actual uncached 64K run | ≥500 TPS | ≥10 TPS | Still unmet; requires quality qualification and fresh confirmation |
| Last completed adaptive 65,536-token diagnostic, external FP2S | 215.243 TPS (304.475 s) | 0.8456 strict TPS, 15 forwards | Actual end-to-end diagnostic, older configuration, unapproved precision; not the required 128-output acceptance |
| Preserved Lucebox compact baseline | 501.25–502.76 TPS | 11.41–11.64 steps/s | Existing engine can reach the speed range with different compact weights; not our adaptive engine or native-quality proof |
| Latest native-source partial run | First three layers: 24.654 s | Not measured | Full 64K input, only 3/40 layers; cannot report model TPS |
| Recent warm synthetic 64K evaluation | Not measured | About 0.765 s for five evaluated positions plus draft seeding | Resident synthetic KV, no expert loads; not five accepted tokens or serving throughput |

The completed adaptive diagnostic is `records/external-initial-65536-ordered-hc.json`. Baseline provenance and acceptance requirements are in `PERFORMANCE_64K_ACCEPTANCE.md`. Later incomplete native full-model attempts do not supersede that diagnostic with a new measured rate.

## Useful work that is real

The repository contains native checkpoint loading, bounded expert-cache and streaming machinery, NVMe Engram lookup, request/context state handling, experimental MTP verification/replay, calibration hooks, and a manual HTTP serving entry point. Those are implemented pieces, not proof that the complete adaptive policy is production-ready. Mixed-tier quality, pressure behavior under realistic concurrent traffic, and full-target MTP acceptance remain open.

Important performance work includes bulk expert matrix multiplication instead of scalar fallbacks, packed routed kernels, bounded index scoring, fused sparse attention, Engram batching/prefetch, and dependency-cone prefill support. These address structural problems, rather than exclusively percentage-level tuning. However, component correctness and speed do not establish full-model quality or elapsed throughput.

The current checkpoint adds an opt-in BF16 compressor projection retaining F32 pooling where the source requires it. The actual first compressed-attention layer fell from 6.976 s to 4.496 s in comparable instrumented partial runs; total first-three-layer time fell from 27.194 s to 24.654 s (about 9.3%). These are first-use partial measurements with compiler activity, not a controlled steady-state full-model speedup. Peak recorded Torch allocation did not decrease. Local quantized output differs slightly from the previous path; global quality is unapproved.

## Where the process went wrong

I let component qualification become the dominant activity without enforcing a regular whole-system checkpoint. That makes it possible to keep making technically valid progress while failing to answer whether the runtime is becoming competitive. The user is right to question this.

Examples: a router microbenchmark improvement compared against a different operator than the runtime already used; warm full evaluations barely changed. Faster indexer sub-operations did not produce a measured attention improvement in the first real-layer probe. Attention score reuse gives a genuine roughly 8–9% tail-kernel improvement, but cannot explain or close a many-fold system gap by itself. Numerous opt-in paths also increase the integration and qualification burden.

I am not blocked on permissions or missing root packages, and there is no evidence of a permanently hung job. The loop risk is methodological: repeatedly choosing another narrow optimization instead of requiring a consolidated candidate to demonstrate end-to-end progress. Native expert storage (~269 GiB) exceeding RAM, expert faults, host dispatch, compilation boundaries, and an unqualified compact base remain system-level issues.

## Proposed reset

1. Freeze new features and kernel experiments. Preserve this checkpoint and existing failed/negative evidence. Do not enable every experimental flag merely because it has an isolated passing test.
2. Specify one reproducible candidate: exact revision, source weights, precision per subsystem, memory limits, enabled kernels, compilation/warmup policy, and request shape. Identify which requested adaptive features actually execute.
3. Qualify numerical behavior against the retained source path on a bounded actual-model screen. Local NMSE or a toy MTP pass is insufficient. Do not silently accept the FP2 base that failed the existing local quality screen.
4. Run one bounded current end-to-end qualification, with compilation separately identified, at most 600 seconds per inference request. Report elapsed prefill, actual decode steps and accepted MTP outputs separately, plus expert bytes/faults, Engram I/O, memory and dispatch costs. Stop early if the elapsed budget already rules out the target. An incomplete run must still identify the dominant cost and produce a useful upper bound.
5. Compare against the preserved fast engine with matched workload and explicit precision differences. Decide whether the next substantial step is adapting its execution schedule, fixing a measured integration bottleneck, or narrowing the adaptive design. Do not default to another series of microbenchmarks.

A successful checkpoint is an honest current performance/quality baseline and a decision supported by its cost breakdown, even if it misses the target. It is not a claim that 500/10 is nearly achieved. Broad implementation should resume only after this review determines which approach merits further work.

## Current handoff

The latest compressor work is a reviewable experimental checkpoint, default off. Its tests include actual compressor weights, pooled-state/continuation replay, quantized-output error measurement, small Transformer MTP correction/rollback and interleaved context isolation, CPU selection/atomicity guards, and serving/calibration regressions. These were already run; this review does not repeat them. Historical fixture/harness failures remain recorded alongside corrected passing runs.

No additional root action is currently requested. No autostart was configured. The overall goal remains incomplete, and no completion notification has been sent.
