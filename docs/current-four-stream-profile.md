# Current four-stream 128K profile

**Historical completed profile, 6 November 2026.** Performance work resumed on
10 November with a fresh capture; see the active profiling record (archived: `docs/profile-driven-prefill-2026-11-10.md`).
The data below remain the previous qualified observations until the new run is finalized.

The 1000 aggregate prefill tokens/s goal remains unmet. The latest validated
untraced run is **569.632 tokens/s** (920.398 s); the previous best is 573.333.
Four fresh 131072-token requests require 524.288 s at the target rate: the latest
untraced execution needs **396.110 s less elapsed time**, or approximately 43%.

The new instrumented run completed all 524288 fresh tokens with zero cache hits,
unchanged runtime hashes, precision, configuration and power mode. Its 1070.785 s
HTTP interval and 489.630 tokens/s are profiling observations, not a regression
comparison. Median sampled GPU clock was 1.537 GHz versus 1.949 GHz in the
untraced run. Expert-cache history also differed. Early severe memory-pressure
samples occurred at approximately 7–41 s; process swap and baseline expert
demand loads, waits, reclaims and reloads remained zero.

## Measured work distribution

Durations below sum kernel intervals within each family. Fractions use the
instrumented HTTP wall. Family sums can overlap; the separately calculated
whole-kernel union is the correct combined occupied interval. Here, total overlap
is only about 43 microseconds, but that observation is not a general assumption.
HC coefficient GEMMs are in the dense row, not counted again in HC kernels.

| Component | Kernel seconds | Fraction of HTTP wall |
|---|---:|---:|
| Dense GEMMs (including HC coefficient dots) | 273.941 | 25.58% |
| Compact expert gate/up | 151.214 | 14.12% |
| Compact expert down | 97.082 | 9.07% |
| Native expert gate/up | 69.391 | 6.48% |
| Native expert down | 41.826 | 3.91% |
| Attention, packing and inverse RoPE | 118.886 | 11.10% |
| Indexer scoring and top-k | 59.180 | 5.53% |
| Conversions | 65.991 | 6.16% |
| HC non-GEMM kernels | 40.475 | 3.78% |
| Other classified kernels | 93.339 | 8.72% |
| Unclassified kernels | 5.121 | 0.48% |

There are 663569 kernels, all uniquely matched to HIP API correlations.
The recorded kernel union is 1016.448 s; 54.337 s lies outside that union.
That remainder includes host orchestration and potentially untraced transfers;
it is not proof of GPU-global idle or wholly removable dispatch cost.

Exclusive host stages are preparation 579.835 s, packed FFN 455.177 s, finish
24.040 s, and other work 11.733 s. These are a different decomposition of the
same request, not additional time to add to the kernel table.

The dense census closes to all 87647 GEMMs: query expansion Q_B 55.724 s,
output-B 52.592 s, eight-group output-A 46.943 s, true-F32 HC dots 35.972 s,
shared gate/up 26.471 s, Engram projections 20.646 s and shared down 12.068 s.
Remaining dense roles and the 16 unresolved tiny calls are preserved in the
census (archived: `docs/evidence/current-selector-dense-role-census/README.md`).

## Representative current expert-kernel measurements

A separate model-free fixture uses the current production module and one retained
late-context four-member route histogram. Inputs and compact weights are synthetic;
per-token route assignments are reconstructed. These are BIG kernels only, not a
whole-FFN or full-server performance prediction. Each row uses its own single
GCEA counter dispatch; rates are not normalized using another pass's duration.

| BIG expert stage | Duration ms | Useful TFLOPs | Read request GB | Write request GB | Read request GB/s | Useful TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| Compact gate/up | 93.827 | 1.6830 | 6.1327 | 0.1872 | 65.36 | 17.94 |
| Compact down | 57.899 | 0.8415 | 5.6040 | 0.7299 | 96.79 | 14.53 |
| Native gate/up | 33.186 | 0.4601 | 4.4522 | 0.0470 | 134.16 | 13.86 |
| Native down | 16.758 | 0.2301 | 0.6399 | 0.1992 | 38.19 | 13.73 |

GCEA request bytes are not independently proven physical DDR bytes. These rows
come from separate instrumented executions, so they do not form one measured
201.7 ms critical path. Source-derived logical traffic is a separate domain.
The compact-GU receipt (archived: `docs/evidence/current-hist-selector-gu-counters/README.md`)
preserves useful versus issued work and the balanced-route comparison.
The lower native rates motivate a matched rocBLAS control: the earlier complete
native-vendor comparison used hipBLASLt, while existing pure-BF16 controls found
rocBLAS faster. Expansion, gathering and native precision conversions must all be
charged before declaring that alternative an improvement.

## What this changes about the next work

The current profile does not reveal a large missing dispatch overlap. Erasing
all time outside recorded kernels while leaving kernel execution unchanged would
still leave 1016.448 s in this instrumented execution. This is a conditional
accounting statement, not a hardware ceiling or a prediction for the untraced
run. A persistent macro-kernel needs to improve operand delivery or arithmetic,
not merely eliminate launch calls, to supply a large gain.

No one family can supply the required system improvement alone. Even halving
all routed expert GEMMs removes only 179.757 s in this profile; halving all dense
GEMMs removes 136.971 s. These are hypothetical additive budgets, not forecasts,
and must not be transferred as measured savings to the untraced run.

The native FP4-to-BF16 codec investigation is now empirically closed. A packed
register-table implementation passed exhaustive GPU decode tests and complete
FFN correctness checks, but improved representative native-heavy complete FFN
by only 1.051x at 128 routes/expert and 1.077x at 341. The three original mixed
rosters measured 1.009x, 1.019x and 0.998x. It fails the predeclared 1.20x gate
and is not integrated. This is an empirical result, unlike the earlier scalar
compile rejection and packed source estimate. See the
complete qualification (archived: `docs/evidence/native-packed-bf16-qualified/README.md`).

The next architecture discriminator is a standalone IREE-compiled Q_B GEMM.
The source gate (archived: `docs/evidence/iree-qb-compile-first/source-gate.md`) identifies explicit
gfx1151 BF16 WMMA support and software-pipeline/tuning interfaces. One exact-layout
compile has preserved BF16 operands, F32 accumulation and canonical BF16 output
rounding in one fused dispatch, with actual gfx1151 WMMA instructions and no
global F32 intermediate or separate transpose kernel. The generated code uses
239 VGPRs and 18 KiB LDS without spills. A standalone, numerical-first native HIP
comparison against rocBLAS completed with full pre/post CPU-reference, FP64
spot, guard and immutable-input checks passing. The default generated kernel
measured 11.799 ms (14.560 TFLOP/s), versus rocBLAS at 7.097 ms
(24.209 TFLOP/s), using 171.799 GFLOPs per call. Both paired rounds were slower
(speedups 0.603x and 0.600x), failing the 1.20x component gate. It is not
integrated. This rejects this default configuration, not all IREE tuning or
compiler backends.
See the compile evidence (archived: `docs/evidence/iree-qb-compile-first/compile-gate.json`). No engine port,
throughput gain or general IQ2 decoder fusion is established. Q_B alone is too
small to close the system gap; this probes whether a different compiler can
supply a useful matrix operand-delivery engine for broader subsequent work.

The subsequent instruction-trace analysis (archived: `docs/evidence/iree-qb-phase-decision/README.md`)
closes this default compiler control. All 204 observed waves are complete. Long
K-stage frontiers are real, but the leading operand packet already has substantial
in-wave prefetch lead; the faster retained rocBLAS trace has less. Extra barriers
do not establish a safe fix, and raw trace ticks do not establish whole-device
idle time. No tuning sweep follows. The next evidence review returns to routed
FFN using retained late-context route histograms and existing stage counters.
The retained full-cohort census (archived: `docs/evidence/retained-route-census-provenance/README.md`)
provides one four-member 8192-token case with 49152 routes and only 4.75%
issued-row padding. It is suitable for a current-kernel synthetic-input probe,
not an exact replay or a census of the latest full-server run. Original per-token
route identities and activations are unavailable; reconstructed assignments must
preserve exact expert counts and six unique experts per token.

The recent Q2 layout candidate remains rejected: exact outputs passed, but
speedups of 0.998x/1.050x missed the 1.20x gate. Its instruction trace did not
support another prefetch variant. Existing negative GU occupancy, persistent
reuse and vendor controls remain relevant; re-running them under a new name is
not the next step.

## Evidence and limits

- Execution, runtime identity and pressure history (archived: `docs/evidence/current-selector-full-profile-completed/README.md`).
- Current correlated stage/family attribution (archived: `docs/evidence/current-selector-full-profile-attribution/README.md`).
- Work and logical-byte accounting limits (archived: `docs/evidence/current-profile-work-accounting/README.md`).
- Direct BF16 source proof (archived: `docs/evidence/native-direct-bf16-source-gate/README.md`).

The trace does not export every matrix argument, route count, expert format or
valid KV-load count. Logical bytes are not measured DDR traffic. Unknown work
numerators stay unknown; no bandwidth or FLOP rate is inferred from padded grid
capacity. Component candidates must be tested with their complete costs and
then validated in the actual four-stream workload before changing the headline
untraced throughput or claiming the goal is achieved.
