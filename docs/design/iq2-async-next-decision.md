# Decision after exact asynchronous GU controls

Do not integrate either asynchronous control or continue fence tuning. Canonical rawGU is about4.9–5.0ms; shared-activation/common-stage-barrier producer control6.86ms; independent weight-only ring6.78ms; qualified local-fence weight-only ring6.37ms. These are256independent quant tiles sharing cached activation data, not fullFFN or serving results. Separate-run comparisons among candidate versions are not a paired causal effect. None demonstrates a substantial gain.

## Operation budget at full N128

A CTA produces128channels×128queries for both G/U atK5120:335,544,320 useful scalar operations. Eight consumers each execute5120WMMA instructions,40960total; at8192operations/instruction this equals the same useful count. Thus this full-tile fixture has no query-padding explanation for its gap. Tail97/64 checks establish correctness, not production-tail performance. Actual per-expert route counts determine serving padding and must not be replaced by this full tile.

Encoded G/U tile bytes are2×128×20×66=337,920. Distinct BF16 activation values are128×5120×2=1,310,720B. Canonical K64 staging reads these once logically perCTA, then serves repeated matrix fragments from LDS. The direct-B candidate has eight consumers; perK16 each lane loads four32B Bfragments. Eight waves×32lanes×128B×320steps=10,485,760B of logical global activation loads perCTA, eight times the unique input. This is logical instruction demand, **not eight times DDR**: lane duplication, identical rows across consumers and the deliberately shared1.31MB X owner can hit caches. Weight decode and ascending matrix work remain unchanged.

Decoded G/U staging writes2×128×5120×2=2,621,440B/CTA. Both designs repeatedly read weight fragments for WMMA. Direct-B removes activation LDS writes/fragment reads but substitutes repeated global fragment loads; it does not eliminate operand delivery. More LDS banks consume61,484B and four additional producer waves. Their theoretical resource bounds do not prove achieved occupancy or overlap.

## What ATT actually isolates

Original-ring selected CU1/SIMD0 has24complete consumers and12complete producers. Four consumer activation-dependent waits sum11.772million overlapping timeline units (3065.5 per observed consumer perK32packet). Four principal producer weight/codec waits sum4.970million (2588.4 per observed producer perpacket). Ready-publication vscnt wait contributes0.780million; retirement waits are tiny directly. These sums overlap across waves and are not wall budgets. Local-fence ISA removes normal-path invalidations/drains, yet still loses; without local ATT no attribution of its remaining waits to cache misses versus scoreboard reuse is justified.

The older shared-X design already addressed global-B duplication, but all384threads waited at every one of160stage barriers. Its ATT/source review identified producer activation delivery and barrier rendezvous costs; simply restoring that design repeats a closed negative experiment. The current independent ring avoids those barriers but pays repeated direct-B delivery and extra producer scheduling. Neither result establishes that codec alone is the remaining bottleneck.

## Architectural discriminator, not another kernel proposal

A cooperative shared-activation ring with independent ready/retire could remove seven eighths of logical activation global-load demand while avoiding common-stage barriers. However, adding full B banks to current three G/U banks exceeds the64KiB single-CTA LDS contract; shrinking banks or geometry changes resource/codec reuse and is a new architecture. Earlier two-bank G/U+B already uses61,440B, leaving only4096B before counters: no free third full activation bank exists. Therefore a claimed2× gain is unsupported without a measured operand/producer budget and a safe ownership redesign.

Before authorizing such a redesign, the useful discriminator is matched local-ring complete-wave attribution: do the large activation waits persist after invalidation removal, and do producer/consumer ready/retire phases overlap productively? Existing original ATT plus negative local timing cannot answer that causally. Even eliminating all GU time cannot remove attention/dense/host costs; route histogram and complete-operation Amdahl bounds remain mandatory. No new implementation, build or GPU test is proposed as automatically warranted by this document.
