Qualified instruction-readiness sample of the unchanged F32 HC prototype. One authorized capture, no rebuild/variant. Original32569 exited0 in5.565s; GDB inferior602169 normal. All original fixture quality/capture/timing/refund checks passed with pins equal. ATT-instrumented timings are not a new performance result.

Exactly265target launches matched the frozen schedule; ordinal1 selected dispatch15, first amplitude1 numerical candidate. One4,658,048-byte trace fits64MiB without cutoff/overflow. Captured codeobject7 is byte-identical to the planned module. All200observed CU1/SIMD0 waves independently pass entry/end/codeobject/PC scope,2480FMAinstruction entries/2560FMAoperations and20barriers, plus monotonic issue=time+stall and bounded timestamp/duration checks. One dual-FMAC counts one instruction entry/two FMA operations. Stitch count equality remains sanity only, not an independent completeness proof.

| Perwave successive FMA issue interval | Median raw units | p90 |
| --- | ---: | ---: |
| Within dot arithmetic |1|42|
| Within square sums |2|29|
| Square sums → first dot |499|9096|
| Between inner K32 iterations |340|592|
| Between K256 stages |25447|50390|

The recurring coefficient frontier0x1e28 `vmcnt(2)` occurs16000times, with raw stall field mean2972/hit and producer links to the first coefficient `global_load_b32`. The later second coefficient frontier0x1e48 averages351. First X delivery0x1c9c `vmcnt(6)` occurs2000times and averages16060/hit. By comparison the inner X-LDS waits0x1da0/1db4/1dc0 average17.81/2.46/3.30. This places the largest observed pacing gaps around global delivery and stage turnover while dot bursts issue tightly; it does not establish global bandwidth, physical FMA utilization or additive causal wall fractions.

Both source barriers lower to `s_barrier; buffer_gl0_inv`. Their instruction stall fields are near zero, but duration fields average4570/3861rawunits per hit at publication/retirement; they are not free or rendezvous-free. Actual SDK producer records link gl0inv2000times to the first coefficient frontier and1800times to the subsequent-stage X frontier. This is readiness linkage, not proof invalidation itself causes the delay. Wait fields overlap across waves and cannot be summed into GPU wall or idle. Timestamp frequency remains unqualified.

The compiler also executes eight SS FMAs on every wave then conditionally selects values, despite wave0-only source publication. That is25%of FMAoperations on non-wave0 and21.875%wasted operations across a complete CTA. The profile does not show FMA capacity as the limiting explanation, so removing this work is not assumed to give the corresponding speedup. No kernel change occurred in this receipt. Raw files and reproducible analyzer remain at `~/.cache/ds41-runs/hc-f32-partial-att-v1` and `bench/analyze_hc_f32_partial_att.py`.
