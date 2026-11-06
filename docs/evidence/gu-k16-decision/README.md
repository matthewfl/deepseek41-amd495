# K16 delivery versus raw WMMA: causal gate

Existing unmodified sustained binary, session17091 terminal0, exclusiveflock, no build/kernel variant. First diagnostic_gu<3>/<4> dispatches8/9 selected. Both full independent BF16-reference output checks pass.64MiBATT,SE0/CU1/SIMD0. All12 LDS-mode and14register-mode observed waves stitch completely, end normally and issue5120WMMA each; captured `.text` equals frozen object. No raw-control capture was made: comparison to raw remains explicitly source/ISA/scope-based. Receipt records exact categories and input hashes.

|Normalized observed entries per WMMA|LDS mode3|Register mode4|
|---|---:|---:|
|SALU/control|1.949|1.949|
|OtherVALU|.573|.574|
|Wait|1.531|.656|
|LDSload|1.003|.00625|
|Barrier|.03457|.03457|

A decoded dual instruction counts one entry. These are instruction populations, not issue cycles. Register-held mode really eliminates loop LDS operands, but still carries about two scalar/control entries perWMMA, predicate/EXEC traffic and loop waits. Its largest stall PCs are actualWMMA instructions:56.78 overlapping stall units/WMMA; waits10.34; SALU9.99. Barrier directstall is small, but barrier **latency** remains8.53/WMMA (177observed barriers/wave including setup/epilogue). Therefore do not infer that barriers are free from their stall field. These overlapping wave units are not additive kernel-wall fractions or measured global idle. Dataflow, scheduling and barrier rendezvous still differ from the raw loop.

Authoritative sustained delivery timing is mode3=1.73762ms/mode4=1.62242ms for48.318GF,27.81/29.78TF/s; the earlier short report~28TF is not the only receipt. Raw occupancy wide193VGPR,128accumulators,55,296dynamicLDS measured45.679TF/s; allocation alone therefore does not explain the gap. Raw executes32768WMMA/wave over640waves/dispatch, versus5120/wave over1152waves for this144CTA GU. It amortizes minimal loop/control and output over6.4× moreWMMA perwave and has no160stagebarriers, actualactivation epilogue or routed predicates. Operand entropy is another measured confound: steady raw varying207VGPR=38.057TF versus44.361uniform. Do not call45.679 an attainable GU ceiling or subtract these measurements as stage costs.

Fulltile TAIL=false is **already tested** in gu-fulltile-control: same253VGPR/55KiB, all fulloutputs exact,13EXECsave/branch/restore guard groups removed around16staticWMMA; actual gain only1.02156×. This directly rejects assuming branch removal explains a large production gap. No explicit depctr/delay flush was observed there. Matrix accumulator reuse/issue and changing EXEC remain hypotheses, not established bank/dependency hazards.

Actual85route snapshots contain2,872,707compact routes. Current threshold65 gives24,744BIG128 query tiles, of which14,680 are complete128tiles (59.33%);13,303SMALL64 expert tiles are separate. This counts query tiles, not channelCTAs or wall. Even transferring the measured2.16% guard speedup to every fullBIGtile has a much smaller wholeFFN ceiling; snapshots are selected bands, not a full-run histogram census.

Decision: no new decode/prefetch variant or TAIL specialization is warranted as a2× strategy. The measured instruction population suggests a useful *diagnostic* would match the raw loop to GU's exact5120WMMA/wave, repeatedK16 varied operands, barrier/control/epilogue workload one change at a time; it would explain the optimistic raw comparison rather than promise serving speed. Existing production guard removal and operand-LDS controls already rule out treating either alone as the missing factor. Further architecture requires demonstrated removal of a large complete-operation cost, not merely lower isolated wait counts. No production changes made.
