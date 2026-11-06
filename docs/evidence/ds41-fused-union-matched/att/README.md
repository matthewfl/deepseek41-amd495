# Matched attention ATT: transpose/LDS pressure, not union-builder cost

Session5229 completed0; first low-union numeric QK/PV/fused dispatches4/6/8 all decode. Captured complete `.text` is identical to the qualified matched codeobject. Selected CU1/SIMD0/SE0,64MiB raw buffer.253 QK waves each128WMMA,203 PV waves each160,104 fused waves672..1040 WMMA in multiples16. Every wave has matching decoded/stitched counts and endpgm; fused has exactly3 barriers per16-WMMA union stage. Aggregated WMMA hit counts agree with CSV. Populations/work differ, so raw sums are not matched device-wall fractions.

Kerneltrace separates builder from consumer: low-case warm medians0.06138ms union versus9.28594ms fused; high-case0.06546 versus11.97872ms. First dispatch of each case excluded; trace/capture perturbs timings. **Builder is not the large negative cost.** Authoritative unprofiled whole intervals remain baseline5.903→8.768ms low and5.644→11.142ms high. No reason to optimize bitmap construction first.

|Observed leading dependency|PC|Stall/hit, sampled units|
|---|---|---:|
|Fused explicit LGKM drain after K/V transpose stores|0x92ac|1711.8|
|Fused scalar transpose/membership stores|0x924c/0x9258/0x9264|332.1/328.7/316.4|
|Fused upcoming union-ID load→KV address|0x9314|331.4|
|Fused next ID/payload completion, before next WMMA|0x9384|831.0|
|Baseline QK selected-ID/query/KV return waits|0x4728/0x47f8/0x477c|1345.5/963.8/775.6|
|Baseline PV KV/probability/ID return waits|0x68c0/0x691c/0x697c|830.7/683.5/612.4|

The fused topLGKM wait follows the scalar16-bit transposed V stores and precedes the publication barrier. Large stall entries also occur on those store instructions themselves, supporting LDS delivery/backpressure as a concrete discriminator; this is stronger than inferring cause solely from195registers. Selected-wave max concurrency QK7/PV7/fused8 is observed residence, not CTA membership/whole-device occupancy. The failed≤192two-CTA register premise is not established as the performance cause.

## Exact source-address concern, not a generic padding proposal

Single latent packet reuse maps `ch=tid+i*512`, `kkey=ch/64`, `kd=(ch%64)*8`. It stores one vector into K, then eight halfwords into `V[(kd+j)*24+kkey]`. A wave32 has fixed kkey and consecutive kd packets. For a fixed halfword j, consecutive lane byte addresses differ by8*24*2=384B, or96dwords. Under a32-bank word-interleave model, all32 lanes hit one bank index; under64banks they alternate two. The exact gfx1151 bank/issue subgroup model and16-bit-store service behavior remain unproven, so this is **address concentration**, not a measured32-way conflict assertion. Existing docs distinguish per-CU versus WGP and32/64 alternatives.

Current baseline PV uses eight dimension packets/key within its dimension64 tile; its lane/key distribution differs. The new shared-KV packet path preserves coalesced global loads but creates a much more concentrated transpose-store lane pattern. An address-swizzled producer mapping or an explicit LDS exchange could change this, but it would introduce new packet ownership/register traffic and must be source-budgeted first. **No new transpose/layout variant is implemented or approved by this receipt.**

Remaining union-ID→KV loads also serialize two packet iterations and may drain prior requests early. Earlier QK/PV raw-prefetch controls already demonstrated only small wins; do not assume fixing another wait produces2×. Fused adds membership/online softmax/rescale and amplified dots. Per observed WMMA: fused13.69VALU entries and5.36LDS entries, versus baselineQK10.38/2.50 and PV10.46/4.25. These are decoded instruction counts, not execution-time proportions. No bank-conflict counter, physicalDDR ceiling or globalidle claim is made.

The implementation is numerically sound locally but this version is not a performance candidate. Trace justifies a focused **source** decision about operand staging; it does not justify a broad kernel sweep or production integration. All jobs finished; no further variant started.
