# Prefix overlap and F16 masks: normal qualification

The joint goal is **not met**. Cold prefill and sustained cold decode pass;
continuation fails. No serving-default promotion or completion notification is
justified. All decode rates below exclude the initial output supplied by prefill.

| Configuration | Cold prefill TPS | Cold sustained decode TPS | Continued sustained decode TPS |
| --- | ---: | ---: | ---: |
| Prior early cohort normal | 515.093377 | 16.208697 | 14.349817 |
| Prefix overlap + F16 masks, latest normal | 510.603022 | 17.075401 | 16.092776 |
| Prior cache4, best observed joint candidate | 518.979874 | 16.754838 | 17.944117 |

Latest measured times are 128.3502 s for 65,536 cold prompt tokens,
7.4376 s for 127 post-prefill cold outputs, and 3.9148 s for 63 continued outputs.
Continuation needs 5.64% more throughput (0.2089 s less decode time) to reach 17.
The prior cache4 profile remains the best observed minimum across both decode
cases, but it also failed the joint goal. Rates from separate profiles cannot
be combined.

Original run:
`~/.cache/ds41-runs/decode17-b2-cache4-prefix-f16mask-normal-v1`,
2026-10-24 19:14:01.811330–19:21:33.643184 UTC, source `1cc09fe`, clean at launch.
The recorded launcher arguments differ from the prior early-cohort normal run
only by output directory. Implementation changes are transaction-owned prefix
overlap and exactly preserved F16 attention masks. All four current executable
and library hashes match launch provenance. GDB exits 0 and the native process
exits normally. Functionality passes, `headline_eligible=true`, `target_met=false`.

Strict settings remain native target/draft, exact indexer, probability ratio 1,
reference-linear 1, reference-QAT/input-RMS 0, paired adaptive/confidence qcap 3,
replacement/route normalization 0 and unfrozen experts. Actual B2 execution is
checkpoint 5/effective 2/qcap 3 with 3/56/29 forwards for warmup/cold/continued.
No SDK, CPU perf, post-timing perf or draft capture is enabled. HIP blocking
requested/actual flags are 4. Continued KV reuse is 65,663 tokens, with nine newly
prefilled tokens. Ready/final process swap and timed memory swap are zero.
All 7,680 baseline groups remain ready, with no demand load/wait/reclaim/reload.

The timed cold log at line 741 proves actual prefix execution: q2,
109 prefix nodes / 5,253 suffix nodes, original allocations retained. It is the
first-submission log per cache runtime, not a per-round counter; it does not
prove that every eligible cold/continued round split. Cohort summaries show
85/85 started/reused plus separate warmup 3/3, with zero mismatches, failed reads
or cancellations. Maintained actual GPU tests separately cover q2–q5 execution,
strict whole-journal rollback, retained state, I/O failure and suffix replay.

Cold emits 127 tokens in 56 rounds, accepting 71/99 proposals; widths are
q1=1/q2=11/q3=44. Continuation emits 63 in 29 rounds, accepting 34/53;
q1=1/q2=3/q3=25. Compared with early cohort normal, measured wall per round is
132.814 vs 132.802 ms cold and 134.993 vs 133.039 ms continued. Higher TPS therefore
does not establish lower per-round execution cost; yields and trajectories
changed. Controller width costs are EMAs, not independent kernel measurements.

Cold Engram READ/WAIT is 5.436000/1.726446 ms per round, continued
8.318448/0.393103. Full-set excluding WAIT is 1.675196/1.742000 ms. READ overlaps
other work and must not be added to WAIT. Prefix submission itself sits inside
the full-set envelope; these fields are not an isolated overlap speedup.

Replay executes 72 times with 9 captures and 14 warmups. All 15 missing-resident-lease
fallbacks are already present in warmup; timed deltas add zero. Peak 4 executions,
17,595 actual HIP nodes, largest 4,882, and 2,051,463 signature bytes remain within
priced bounds. No timed range/arena/provider eviction is recorded. Terminal
cleanup retires four signatures/three executions by range; an empty arena clear
can update the last-reason string without adding an eviction.

Ready/timed/final owner snapshots are valid. Timed publication reaches 81 versions,
81 hot and 1,522,851,840 optional physical bytes, with no load failures and no native
replacement activity. Prior early-cohort normal had 21 hot versions/394,813,440B;
prior cache4 had 38/733,224,960B. These changing rosters and acceptance trajectories
preclude isolated attribution to either new optimization. Snapshots are not
proof of global physical high-water marks.

Read-only observations during startup and after shutdown both show OS balanced,
CPU governor powersave and EPP balance_performance. Actual sysfs paths, timestamps
and outputs are saved in `power-policy-observed.json`; these are not launch-time
observations. Chassis mode remains unknown and was not changed. No power policy
change was performed by this audit. The adjacent JSON preserves exact clocks,
settings, execution evidence, snapshot scope and hashes without changing originals.
