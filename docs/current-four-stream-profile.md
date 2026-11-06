# Current four-stream 128K profile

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
[census](evidence/current-selector-dense-role-census/README.md).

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

The next bounded implementation gate targets **native FP4-to-BF16 decoding**.
The current packet path performs F32 magnitude lookup, scale multiplication and
software BF16 rounding. For scale exponents 2–252 the result can instead be
constructed exactly as BF16 bits; exceptional exponents retain the original
arithmetic. An exhaustive CPU proof covers all 4096 code/exponent combinations.
This differs from the rejected levels-only bit formula, which retained multiply
and rounding. The fixed private compile has now failed its predeclared instruction-reduction
gate: a favorable normal-path region has 132 instructions / 112 VALU entries,
versus 131 / 85 in the baseline. Integer construction offsets the eliminated
floating-point work. GU allocation is unchanged; both down kernels need five
more VGPRs, with no spills. This implementation is closed before GPU tests;
there is no measured slowdown or universal rejection of the mathematical idea.
No runtime/default change or speedup is claimed. Native GU/down
occupy 111.217 s here, so even a strong win is only one contribution toward the
full target; this cannot be presented as a complete 1000 tokens/s strategy.

The recent Q2 layout candidate remains rejected: exact outputs passed, but
speedups of 0.998x/1.050x missed the 1.20x gate. Its instruction trace did not
support another prefetch variant. Existing negative GU occupancy, persistent
reuse and vendor controls remain relevant; re-running them under a new name is
not the next step.

## Evidence and limits

- [Execution, runtime identity and pressure history](evidence/current-selector-full-profile-completed/README.md).
- [Current correlated stage/family attribution](evidence/current-selector-full-profile-attribution/README.md).
- [Work and logical-byte accounting limits](evidence/current-profile-work-accounting/README.md).
- [Direct BF16 source proof](evidence/native-direct-bf16-source-gate/README.md).

The trace does not export every matrix argument, route count, expert format or
valid KV-load count. Logical bytes are not measured DDR traffic. Unknown work
numerators stay unknown; no bandwidth or FLOP rate is inferred from padded grid
capacity. Component candidates must be tested with their complete costs and
then validated in the actual four-stream workload before changing the headline
untraced throughput or claiming the goal is achieved.
