# Instruction-level trace of the actual compact GU kernel

Advanced Thread Trace works on this gfx1151 machine with the installed private SDK 7.14 and its decoder. Session24228 exited0; the shared GPU flock was released. No root action, driver change, rebuild, clock change or model loading was needed. The command and full decoder instruction statistics are retained here. Machine-local raw trace, code objects and decoded wave timelines are recorded in summary.json with hashes.

The existing exact GU-control binary ran with `DS41_LOOKUP_BASELINE_ONLY=1`: both control labels call the original production kernel. Its printed early-lookup label is therefore NOT candidate performance evidence. The capture selects only the first original large GU dispatch, uniform eight experts with128 routes each and144CTAs. SE0, targetCU/WGP1, SIMD0 and a16MiB trace buffer bound the capture; emitted raw ATT is about5.9MiB. Decoder statistics contain81,920 dynamic WMMA hits, consistent with16 observed waves ×5120 WMMA/wave. This is a selected hardware sample, not all CUs or the full runtime.

The decoder attributes the two largest latency/stall sites to waits *before* current matrix work:

| Address | Instruction | Hits | Decoder latency | Decoder stall |
|---|---|---:|---:|---:|
|0x519494|s_waitcnt vmcnt(0) lgkmcnt(0)|1264|1,124,085|1,122,821|
|0x5195c0|s_waitcnt vmcnt(0) lgkmcnt(0)|1264|1,307,423|1,306,159|
|0x5199d0|s_barrier|1280|887,213|580|
|0x5193a8|s_barrier|1280|586,182|817|
|0x51a064|s_waitcnt vmcnt(3)|1264|486,083|484,819|
|0x51a58c|s_waitcnt vmcnt(1)|1264|391,448|390,184|

These are the decoder's aggregate instruction statistics across observed waves. They are not exclusive device-wall time, calibrated DDR-latency fractions or an additive speedup budget. In particular barrier latency and its much smaller stall field differ; do not silently equate the columns. The per-wave timelines remain available for further interpretation. No dropped-buffer warning appeared, but that alone is not a universal completeness guarantee.

Immediately before0x519494/0x5195c0 are flat64-bit IQ2-code loads and d16 scale loads. Immediately afterward are v_mov_b16 operations combining scale halves. Thus source-level prefetch is not sufficient evidence of asynchronous overlap: the compiled code contains substantial completion waits inside preparation of the next packet, before the current WMMA loop. The next source/ISA audit checks whether half-register packing is forcing that dependency and whether it can be avoided at unchanged register usage. This is more discriminating than attributing every wait to post-WMMA grid lookups or DDR bandwidth.

Post-WMMA grid/sign lookup waits are also present at0x519a8c,0x51a064,0x51a58c and0x51a690. The previous exact early-lookup candidate moved those loads but added39% VALU and regressed14–16%; that result is retained rather than replayed as a new idea. The independent LDS-fragment j-outer candidate also preserved bits/resources and moved its intended loads, but regressed2–3%. Neither is integrated.

The successful ATT capture changes the next action: instruction-level wait attribution is now available, so future scheduling changes should address these measured PCs and verify the resulting machine code, not merely rearrange source loops.
