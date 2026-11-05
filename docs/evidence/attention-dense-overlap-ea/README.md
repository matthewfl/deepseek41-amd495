# One attention + Q_B external-request discriminator

Session16096, exit0, no build/tuning; existing qualified control binary. Exclusive GPU lock released. Exactly five selected dispatches3–7. All four size-bin counter values finite, 128B and64B bins nonzero; no retry. Initial independent-stream attention and dense calls precede validation and warm timing; counter collection changes scheduling. These are instrumented per-dispatch rates, not unprofiled bandwidth or overlap timings.

Actual geometry T2048,H64,D512, compressed history65536 rows, raw backing2176 rows, raw visible128/selected512. Selection respects ratio2 frontier for token positions129024–131071. Q_B M32768,N2048,K1280 BF16 operands/output,F32 accumulation. Final FP64 spot checks and all state equality checks PASS. Existing unprofiled paired result1.005x remains the overlap performance evidence.

|Stage|EA read bytes|Profiled ms|EA GB/s|
|---|---:|---:|---:|
|Q pack|302003712|1.725200|175.05|
|QK|1306792000|14.275479|91.54|
|Softmax|335552512|4.286760|78.28|
|PV|1271557184|11.486599|110.70|
|Q_B|606312704|7.023919|86.32|

Bytes=sum(size-bin-count*32/64/96/128), GL2C→EA read-request traffic. This is not an independently partitioned DRAM-operand census. Read-only245.314GB/s reference is not a bound on simultaneous reads+writes; these kernels write substantial outputs and may incur cache writeback/ownership traffic outside measured reads. Thus low read rates alone do not prove DDR irrelevant.

## Logical source traffic, independently derived

Current production `fattn-ds41-two-pass.cuh` fixes H64,D512,S640 and packetized tiles64×64. The following are source-request bytes BEFORE cache, not claimed external bytes; metadata/control accesses are omitted unless stated.

* Pack reads T*H*D*4=268435456B Q, writes134217728B half Q. RoPE last64 dimensions reload T*H*64*4=33554432B coefficients logically (shared across heads); sum301989888B main logical reads closely matches302003712B EA. The aggregate match does not independently identify coefficient reuse versus Q request amplification;33.55MB is only a logical coefficient-reuse ceiling, not a large whole-model win.
* QK has10 keytiles/query; each block loads64 heads×512 half Q and64 keys×512 half KV. Each stream therefore requests T*640*512*2=1342177280B, total2684354560B before control loads; output scores T*H*640*4=335544320B. EA1.307GB is substantially below logical Q+KV2.684GB, so some cache/coalescing reuse exists; cannot assign the external portion to Q or KV individually.
* Softmax loops over all640 scores twice:671088640B logical score reads, plus repeated sink access; writes167772160B probabilities+524288B denominators. EA335552512B is approximately one score-buffer read, consistent with reuse on second traversal, not proof of an exact cache mechanism.
* PV has8 dimensiontiles/query. Each tile reloads64 heads×640 half probabilities:1342177280B total logical P reads; it also reads T*640*512*2=1342177280B KV, for2684354560B main reads. Denominator reads at each scalar output and last64-dimension RoPE coefficient loads add source requests with substantial within-wave reuse. Output F32 context268435456B. EA1.272GB cannot be uniquely partitioned into P/KV.
* Q_B128×128 output tiles imply256*16=4096 tiles; straightforward per-tile operands request1342177280B each W and X (2.684GB total); unique W83886080B/X5242880B, output134217728B. Actual internal Tensile prefetch/load details can differ; this is a tile-level logical model, not an ISA-load census. EA606MB lies between unique and tile-reload estimates.

Observed QK/PV read traffic is large (~1.3GB each), but their read rates91–111GB/s and failed net overlap motivate investigating LDS/MMA/issue/operand staging as well as total memory traffic. No decisive DDR-vs-LDS attribution follows from this group alone. Fusion proposals must retain exact FP32/half boundaries and account for output write traffic; no new implementation is authorized by these counters.
