# Actual 64K decode-only profile audit

The diagnostic completed with GDB exit 0, clean native shutdown and a verified
clean CPU perf flush. It is explicitly headline-ineligible. Instrumented rates
were 505.0115 cold prefill, 14.4105 cold sustained decode and 15.9401 continued
sustained decode TPS; they do not qualify the normal-performance goal.

Run: `~/.cache/ds41-runs/decode17-b2-cache4-early-decode-profile-v1`, source
`1f77461`. Original settings remain native target/draft, strict ratio 1, exact
indexer, paired B2/qcap3, cache4, early cohort prefetch, unfrozen experts and
replacement/route normalization OFF. Requested/actual blocking flags are 4.
Ready/final native process swap and timed memory swap are zero. Power policy
remains balanced/powersave/balance_performance without changes. All four current
executable/library hashes match original launch provenance.

Actual SDK controls resolve. The fresh 20-sample timestamp probe uniquely matches
CLOCK_MONOTONIC. All 435,938 kernel records lie entirely inside 83 paired selected
regions: 59 cold and 24 continued, exactly the native round counts. Every region
contains kernels (4,605–5,649 per cold round; 4,605–5,633 continued). Warmup has
three native rounds but zero selected regions or kernels; prefill contributes no
kernel trace events. This proves collection coverage by round, not an independent
expected count of every operation.

| Native decode envelope | Wall | Kernel union | Uncovered wall | Kernel union per round |
| --- | ---: | ---: | ---: | ---: |
| Cold, 59 rounds |8.816766 s |7.102062 s |1.714703 s |120.374 ms |
| Continued, 24 rounds |3.956065 s |3.130749 s |0.825316 s |130.448 ms |

Uncovered wall is 29.06/34.39 ms per round, not a measured CPU critical path.
HTTP-case uncovered time includes intentionally untraced prefill and must not be
used for that conclusion. Kernel family names also cannot independently separate
draft versus target roles. Maintained `analyze_kernel_profile.py` produced
`kernel-analysis-independent.json` using the fresh clock probe.

CPU perf records clean flush with expected requested SIGINT exit−2, readable
145,346,100-byte data and no forced kill. Maintained `analyze_spec_cpu_perf.py`
produced `cpu-analysis-independent.json`. Cold native decode contains 4,699
samples: 3,767 SDK-visible, 891 HSA/unresolved/other and 41 application-visible.
Continued has 2,123 samples, including 1,970 without decoded frames, so it cannot
support precise application attribution. SDK-visible includes application calls
through instrumented libraries; it is not equivalent to profiler-worker time.
Inclusive samples overlap and must not be added to GPU durations.

The paused-before-cold-native envelope still contains 25,639 CPU samples across
129.787 s, mainly two HSA stacks; 12,312 contain visible SDK frames and 13,171 are
unresolved/other. The tiny idle smoke therefore did not establish negligible
active-prefill CPU overhead. This record does not identify all those stacks as
SDK pollers or establish a normal-run CPU budget.

All ready/timed/final owner snapshots are invalid and omit the owner object.
Normal publication is configured and experts are unfrozen, but actual publication
counts/hot roster are unavailable in this diagnostic; do not infer zero or invent
totals. This limits comparison against prior normal runs. Original records remain
untouched; adjacent `audit.json` preserves verdicts, coverage, hashes and bounded
analysis. No performance or quality setting is promoted by this profile.
