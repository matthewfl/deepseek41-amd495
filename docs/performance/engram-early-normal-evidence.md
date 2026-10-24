# Early exact-cohort Engram prefetch: normal qualification

The joint goal is **not met**. The normal run completed successfully with GDB
exit 0, clean native shutdown and `headline_eligible=true`, but both sustained
decode samples are below 17 TPS. Decode below excludes the first token supplied
by prefill; completion-token rates including that token are not the goal metric.

| Configuration | Cold prefill TPS | Cold sustained decode TPS | Continued sustained decode TPS |
| --- | ---: | ---: | ---: |
| Prior paired B2 / cache4 | 518.979874 | 16.754838 | 17.944117 |
| Early cohort prefetch | 515.093377 | 16.208697 | 14.349817 |

Run: `~/.cache/ds41-runs/decode17-q3-seed-block2-confidence-engram-early-normal-v1`,
2026-10-24 17:53:42.121950–18:01:16.197958 UTC, compiled source `28b9ff4`.
Launch arguments match the recorded cache4 reference except the output directory;
the intentional implementation change is early exact-cohort prefetch with its
explicitly increased admission. All four current executable/library hashes match
the original provenance. The adjacent JSON retains hashes and exact case clocks.

Strict target settings remain exact indexer, probability ratio 1, reference
linear 1, QAT/RMS 0, replacement/route normalization 0 and unfrozen publication.
The checkpoint block is 5; actual qualified block 2 / qcap 3 executed 3 warmup,
59 cold and 33 continued forwards. No SDK, CPU perf or draft capture was active.
HIP blocking flags requested/actual are 4. Ready/final native VmSwap and timed
process swap are zero. Continued prefix reuse is 65,663 tokens. Power policy is
unchanged balanced / powersave / balance_performance; chassis state is recorded
as unknown and unchanged at the user's request.

Actual cohort execution is proven by terminal `cohort_started=92` and
`cohort_reused=92` (plus the separate warmup 3/3), with no mismatches, failures or
cancellations. This proves execution, not an isolated throughput benefit.
Cold native rounds emit 127 tokens over 59 rounds, with 68/94 proposals accepted;
continued emits 63 over 33 rounds, with 30/47 accepted. Width counts are cold
q2=24/q3=35 and continued q1=1/q2=17/q3=15. Prior rounds were 56 and 25,
accepting 71/94 and 38/45. Different proposal histories, widths and hot rosters
prevent attribution of the rate changes solely to prefetch.

Cold Engram READ/WAIT is 4.323712/1.598542 ms per round versus prior
3.725018/2.503268; continued is 11.937667/2.959818 versus
4.615480/0.972760. READ measures transport work and overlaps computation; it
must not be added to WAIT. Full-set excluding WAIT is 0.553508/0.577697 ms,
versus prior 0.543893/0.651400. Width costs are controller EMAs, not independent
kernel timing measurements.

Replay executed 79 times with 10 captures and 13 warmups. All 15 lease fallbacks
were already present in the warmup snapshot; both timed request deltas add zero.
Peak four live executions use 18,281 HIP nodes (largest 5,077) and 2,095,131
signature bytes, within the accepted 32,768 / 8,192 / 8 MiB bounds. Timed
snapshots show no range/arena/provider evictions; shutdown clears four signatures
and three executions by range. Admission retains ordinary opaque 1 GiB plus
separately priced replay 256 MiB. Timed owner publication is 21 versions / 21 hot,
394,813,440 physical bytes, with zero load failures and replacement counters zero.
These are snapshots, not a global physical high-water proof.

The original `power-metrics.jsonl` is preserved. Its derived `core_mw` field is
incorrect: it sums eight u16 values at byte 132. The new, separately labelled
`power-metrics-decoded.jsonl` decodes the existing raw payload using the maintained
sampler layout: one little-endian u32 at 132 for core power, with socket/gfx,
clock/limit, temperature and seven throttle fields. It contains 457 samples.
GPU busy was not sampled and cannot be reconstructed. These external samples do
not change the qualification rates or establish a causal power comparison.
