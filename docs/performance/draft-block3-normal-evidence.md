# Effective draft block3 normal qualification: joint goal unmet

`decode17-q3-seed-block3-normal-v1` completes on clean06c36a2. Cold prefill524.341693TPS and cold decode17.054076 pass their thresholds; continued15.070328 fails17. Functional/headline eligibility pass; joint target remains false. No completion notification is warranted.

Independent audit verifies four current executable/library hashes, provenance/configuration agreement, GDB exit0, all case exits0, HIP device0 flags4 and ready/final VmSwap0. Relative to seed-v1 the only environment differences are draft block absent→3 and explicit normalization absent→0; native replacement remains0. Exact fixedq3 target verification, ratio1, referenceQAT0/linear1/RMS0, normal expert publication, shared maps, seed reads and other kernel settings remain unchanged. No hardware/OS policy changed.

Actual block execution is stronger than the flag: four configuration and four terminal rows all report checkpoint5/effective3/q_cap3, qualified immutable weights. Forward counts are3warmup,53cold,29continued,62diagnostic, all nonzero. New qualifier evidence helper b647d5d was added while this run was active and was **not** used by the running script. It was applied offline to the completed log and returns configured/executed true; this derived result is stored only in adjacent evidence JSON. Original results/provenance were not modified.

No SDK was active. Perf attached6.797ms after the continued timed case ended and sampled only the additional diagnostic; clean flush, no forced kill. Continued reused65663 cached tokens. Timed owner snapshot is valid:17publications,14hot versions/263,208,960bytes, zero load failures and all native-replacement counters0. Ready owner snapshot is invalid. Terminal12captures/135replays/0fallbacks include the diagnostic and are not timed-only counts.

| Metric | Seed block5 baseline | Effective block3 |
|---|---:|---:|
| Cold rounds / speculative output |53 /127|53 /127|
| Cold accepted / proposed |74 /105|74 /105|
| Cold round envelope mean ms |146.78|140.56|
| Cold exposed Engram WAIT ms/round |3.584830|0.001679|
| Continued rounds / speculative output |29 /63|29 /63|
| Continued accepted / proposed |34 /58|34 /57|
| Continued round envelope mean ms |148.42|144.25|
| Continued exposed Engram WAIT ms/round |3.442138|2.478241|

The last cold timing prefix at step32 reports draft9.9→7.5ms and head2.3→2.2ms; verify also changes134.1→131.1ms. Continued's last printed prefix is only step4, draft10.9→8.5ms. These are prefix cumulative means, **not full-request means**. The observed ~2.4ms draft reduction agrees with the separate captured-state component screen, but lower exposed I/O wait, changed target timing and different hot roster prevent attributing the full throughput change solely to block3. Baseline hot roster was17versions/319,610,880bytes.

The smaller bidirectional drafter is numerically different and may propose different tokens. Strict unchanged target verification accepts only target greedy matches and uses the target bonus on mismatch; exact commit/rollback remains required. Offline32capturedstates produced identical first-two proposal chains across blocks3/4/5, but this does not prove universal proposal equality. This trial establishes neither isolated target-quality improvement nor joint goal completion.
