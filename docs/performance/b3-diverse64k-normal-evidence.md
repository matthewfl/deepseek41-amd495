# Native B3 paired fixed-suite result

The clarified pooled goal remains unmet: **16.698645 TPS** sustained decode, versus previous B2 suite **16.839519 TPS**. This is not a winning configuration. Pooled prefill **506.490922 TPS** and minimum **502.607136 TPS** pass 500; all four preselected cases completed. Functionality passed and GDB0. No default promotion or completion notification.

| Sequence | Prefill TPS | Decode TPS | Outputs/round | Mean round ms | Accepted/proposed |
|---|---:|---:|---:|---:|---:|
| cold64k | 512.598699 | 16.053891 | 2.0079 | 125.092 | 128/193 |
| suite-code64k | 502.607136 | 18.462207 | 2.6562 | 143.906 | 159/209 |
| suite-science64k | 508.112542 | 16.247834 | 2.0565 | 126.591 | 131/200 |
| suite-practical64k | 502.780653 | 16.249904 | 2.0565 | 126.579 | 131/196 |

The metric is 1020 post-prefill outputs divided by summed native decode seconds. Each sequence has 65536 actual and freshly prefilled tokens, cache 0 and 256 completed outputs. The separate KV-reusing follow-up is excluded. Arithmetic mean, if inspected, is separate. No slow/incomplete/EOS sample was discarded. Six summaries map uniquely by CLOCK_MONOTONIC containment and generated count, not request ordering. Width/cost snapshots are preserved in JSON; EMAs are not independent benchmark timings.

Source f924255 native B3 paired qcap4 keeps strict ratio1/exact target/native source weights and unchanged memory/power policies. Actual B3/qcap4 nonzero-forward proof is preserved. This build predates q4 vocabulary batching; q4 uses legacy scans while q2/q3 may batch. No SDK/perf/capture instrumentation. All four current payload hashes matched before further builds. Timed process swap 0, final VmSwap 0 and normal publication remained active. Startup/final read-only power is balanced/powersave/balance_performance, chassis unknown and untouched.

Different accepted trajectories and expert rosters prevent attributing isolated losses to width/controller or any kernel. The prior B2 suite remains best measured under the clarified scope; neither result reaches 17 pooled TPS.
