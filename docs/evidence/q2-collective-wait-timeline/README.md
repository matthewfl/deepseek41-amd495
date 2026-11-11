# Collective expert-down wait intervals

This CPU-only analysis reuses qualified complete ATT captures; no kernel, model,
service or power setting changes. It distinguishes per-wave accumulated stalls
from intervals in which **none of the recorded waves is in EXEC**. The latter is
still a selected-SIMD decoder observation, not global GPU idle or matrix-pipe
utilization. Instruction stall spans and wait categories overlap.

| Capture | Observed waves | No EXEC / resident interval | No EXEC inside any working wave's first-to-last WMMA interval |
| --- | ---: | ---: | ---: |
| Current Q2, cold numerical dispatch | 36 (32 working) | 21.85% | 21.39% |
| Quad-palette, separate cold dispatch | 34 (30 working) | 24.78% | 19.27% |
| Current Q2, retained warm filtered production-kernel dispatch | 3094 (6 working) | 21.82% | 14.46% |

Every wave timeline closes exactly. Existing same-slot overlap checks pass for
the two cold captures. Every working wave has the expected 1152 WMMA entries.
The warm capture deliberately contains only two real expert descriptors and
many sentinel returns: it is not a real server work distribution. Its total
resident interval includes extensive sentinel scheduling. Restricting attention
to intervals with a working wave between its first and last WMMA prevents that
sentinel tail from being mistaken for a matrix-body stall. These are different
wave populations and cold/warm scopes, not a matched candidate latency test.

## What the waits support

In the cold current capture, 286130 of 513910 non-EXEC ticks overlap at least one
decoded wait-stall span. Of those non-EXEC ticks, 212916 overlap a combined
VMEM/LGKM wait. Those categories are nonexclusive and are not summed. In the warm
capture, 49560 of 342707 matrix-lifetime ticks have no recorded EXEC wave.
This is evidence against treating summed per-wave stalls as freely removable
whole-operation time. It does not prove only that fraction could be optimized:
EXEC can still include poor issue efficiency and dependencies.

The largest cold summed wait site, PC 0x53e488, follows two flat scale-byte loads,
a flat q-code load and a flat scale-pair load. Its combined VMEM/LGKM counter
syntax **does not prove simultaneous DDR and LDS service**: FLAT participates in
both counter domains. The existing production ATT receipt identifies the same
PC class. The already-qualified scale-word experiment removes these immediate
assembly waits but achieves only 1.018x down / 1.024x complete FFN, with overlapping
timing ranges. Repeating that change or inferring a new large prefetch gain from
this intersection would ignore measured evidence.

The quad-palette reduces decoder instructions but adds shuffles and has a larger
cold prologue/non-matrix interval; its separate timings already regress. The
lower matrix-lifetime non-EXEC fraction here does not reverse that negative.

## Decision

No new Q2 scale-prefetch, palette or occupancy variant follows. This audit does
not identify the substantial whole-FFN reduction needed for the 1000-TPS target.
Future architecture selection must establish savings in complete matrix delivery
and execution, including EXEC intervals, rather than equating all-wave wait sums
with an available overlap budget. The 569.632-TPS untraced baseline is unchanged.

Reproduce with `bench/analyze_att_collective_waits.py UI_DIRECTORY` and
`bench/analyze_att_wave_timeline.py UI_DIRECTORY`. Input wave/code SHA256 pins
are embedded in each JSON. Original raw captures and their independent integrity
checks remain under `~/.cache/ds41-runs/q2-quad-palette-att-v1/` and
`~/.cache/ds41-runs/current-q2-big-production-att-v1/`; their existing receipts
establish entry/end/function/module identity. No uncalibrated tick is converted
to milliseconds and no observation is extrapolated into server throughput.
