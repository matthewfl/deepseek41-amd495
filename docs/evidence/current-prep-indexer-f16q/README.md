Existing post-QAT F16 query control closed at the complete-PREP material gate. No device/runtime changes, extra trace or tuning variant.

A retained-source/result search found no isolated current Dense/CACHE_B F16-query result; older sparse-profile defaults do not isolate it. Source graph2234 already casts the QAT query once when LUCE_DS4_INDEXER_F16_Q=1. QAT values are exactly representable in F16, so this is transport reuse rather than a new numerical approximation. The actual ATT query-load wait justified one existing-setting control.

Before execution, source review caught a confound: the current automatic CACHE_B policy defaults true only for F32 queries. A flag-only run would disable key caching. That environment was **never run**. The reviewed run explicitly set GGML_DS4_INDEXER_M32_CACHE_B=1 for both arms, preserving production baseline behavior and enabling the existing cached F16-query specialization. The v4 source and artifacts remain untouched.

New host-only v5 build64235 compiled/linked0 in25.150/0.065s against frozen v4 archives/DSOs. Numerical/timing run33423 exited0 in13.467s, GDB inferior599936 normal. All source/binary/runtime pins agree. Baseline0 reference versus restored candidate1 passed full cache/counters/selection carrier/output/pinned coefficient byte equality, finite/nonzero, poisoning, no-dense-mask, immutable and final refund checks. Census shows candidate CPY F16[128,32,2048] (16MiB), proving the cast is active. No extra kernel trace was justified after the timing gate failed; target F16_Q specialization follows the existing typed dispatcher, not an independently traced symbol claim.

Source8 timing used ABBAABBA census0 calls after one numerical/census call per arm, restoring all inputs before each and validating all outputs/state afterwards. Restoration, poisoning, comparison and graph retirement are outside each complete-PREP wall timer.

| Arm | Four wall samples ms | Median ms |
| --- | --- | ---: |
| F32 query |194.346,196.679,194.395,194.796|194.5955|
| F16 query |202.039,204.443,192.240,190.930|197.1395|

Baseline/candidate ratio0.98710×; paired rounds0.96197× and1.01571× reverse direction. This misses the predeclared1.1× whole-PREP follow-up gate. Scorer-isolated timing was not measured; attention telemetry includes other kernels and is not a scorer substitute. The modest difference and drift do not establish a universal regression, but no material complete-PREP benefit supports integration or another variant. Consumer9 also passed the cross-arm carrier/state/output check; it performs no scoring.

Sizing evaluated both flags and both layers before payload allocation; candidate source8 arena rose667,177,088→671,371,392B. The maximum conservative envelope remained below16GiB and actual provider refunds passed. This is a single synthetic late128K packet, not model quality, production admission or end-to-end TPS evidence. Raw immutable artifacts are at `~/.cache/ds41-runs/current-prep-packet-f16q-v5`.
