# QK operand-dependency instruction trace

Session86733 exited0, exclusive lock released; no compile/new kernel. Existing overlap control unchanged, first `qk_tiled` occurrence only, CU1/SIMD0,32MiB buffer. Exactly one raw ATT. Decoder completed without an incomplete/cutoff warning. This does not establish universal whole-device coverage. Shape T2048,H64,D512,65536 compressed backing rows, rawvisible128/selected512, ratio2 causal frontiers. FP64 spot/state checks PASS.

Resources:112 VGPR,128 SGPR,18432B LDS, scratch0,128threads. Do not infer actual resident occupancy solely from these counts. Instrumented QK duration14.190478ms is not an unprofiled throughput claim.

Largest observed-wave Stall entries, codeobject2:

|PC|Instruction|Hits|Stall|Stall/hit|Immediate dependency|
|---|---|---:|---:|---:|---|
|0x3a28|s_waitcnt vmcnt(0)|32512|41589766|1279.2|KV packet→ds_store_b128|
|0x3af8|s_waitcnt vmcnt(0)|32512|29456806|906.0|selected-row ID global_load_b32→KV address/bounds|
|0x3a7c|s_waitcnt vmcnt(0)|32512|23508781|723.1|packed-Q global_load_b128→query LDS store|

ISA: Q packet load0x3a6c→wait0x3a7c→LDS store0x3a80. Selected ID load0x3ae4→wait0x3af8→predicates/address→KV packet load0x3b6c→branch0x3a14→wait0x3a28→LDS store0x3a2c. This is a serial dependency chain within packet staging, before the matrix block. The source packet loop repeats selected_row inside each64-dimension slice and each packet; observed hitcount32512=32*1016 matches four packet iterations×eight K64 slices per observed wave, without proving everywave complete.

At0x37c0 barrier Latency5763864 but Stall1278; these fields must remain separate. Largest Idle sites are LDS loads0x38c0 (728371) and0x392c (598680), followed by global/control sites. They are decoder-observed wave counters, not exclusive whole-device idle or calibrated wall-time fractions. No sum is offered as a speedup ceiling.

Measured payload and dependent-ID waits justify a narrowly controlled staging/dependency investigation. They do not prove DDR bandwidth saturation, establish a precise memory hierarchy latency, or guarantee a32-register prefetch occupancy/correctness outcome. No optimization or production change included.
