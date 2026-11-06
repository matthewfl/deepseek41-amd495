The single authorized compressed-K256 LDS control is closed: both route cases are slower than the qualified cached-scale global-selector baseline. No full-FFN followup, profiling, or tile/phase variants follow this result.

| Routed queries | Cached baseline median ms | Compressed LDS median ms | Baseline/candidate | ABBA round ratios |
|---|---:|---:|---:|---|
|128|2.24734782|2.393626825|0.938888|0.936316 / 0.950986|
|341|6.23112730|6.600695250|0.944011|0.963109 / 0.938744|

These are medians of four whole hidden-only GU GPU-event window means per arm. Each case used matched three-second warmups then two ABBA rounds with at least one second active event time per window. Candidate latency increased 6.51%/5.93%. Baseline round drift was +1.30%/-4.31%; candidate drift -0.26%/-1.83%. Both paired rounds lose in both cases. Firmware-filtered raw telemetry is retained at 50ms with all 264 bytes; it does not establish a causal clock or traffic explanation. The predeclared followup gate required at least 1.2x in both cases.

Original runner handle92363 exited0; both GDB inferiors exited normally. Twenty distinct block scales per row and every transition were verified. Full poisoned F32 and BF16 comparisons against canonical/global cached/CPU-expanded references, FP64 spots, fresh post-timing reexecution of all hidden arms plus independent reference, and seven before/after immutable input checks all passed. Source, binary, device object, helper, codebook and copied DSO pins matched. No tolerance was changed and no retry occurred. Production runtime was unchanged by this private experiment.

The compile gate reports 219 VGPR, 64,512 LDS bytes, no private bytes/spills, all21 prior device functions unchanged, and exact16 static WMMA operand/order agreement. Two raw banks and one decoded K32 matrix bank fit; staging barriers increase from161 to322 per CTA. The result rejects this combined delivery schedule as a practical improvement; it does not isolate which added LDS, publication, or instruction costs dominate.
