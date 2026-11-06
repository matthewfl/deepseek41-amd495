# BM256/BN128/BK32/NT512 compact GU: source gate

Source/evidence only; no implementation, compile, resource measurement or GPU test. This exact all-wave geometry was not found among retained controls. It differs from BM128/NT256 K32 double-buffering (failed with181 spills), BM32 occupancy control, BM64/BN256 and producer/consumer rings. Those negatives do not constitute a timing result for this shape.

## Equal work and source changes required

Baseline is BM128/BN128/BK64,256threads, WTM32/WTN64; proposed BM256/BN128/BK32,512threads with the same wave tile. Each wave still owns128 F32 accumulator words (gate+up), and16 WMMA per K16. There are16waves/CTA instead of8. For each output the K16 sequence remains0,16,32,...,5104; canonical decoded BF16 weights, BF16 input and clamp/SwiGLU/BF16hidden must remain unchanged.

For equal4,194,304 useful FLOPs (4*BM*BN*BK), encoded G/U payload is4,224B in either case. Unique input BF16 operand bytes are16,384B versus8,192B. The sum20,608→12,416B is a39.75% reduction ONLY in this encoded-weight-plus-activation tile proxy. It excludes grid/sign lookup traffic, fragment LDS delivery, output, cache reuse and transaction effects; it is not physical DDR reduction or a throughput prediction. Weight-address aliasing already cut requests95.6% with only1.112x warm speedup, so reducing an address/request population is insufficient evidence of a dominant bandwidth limit.

The existing globals MMB_BK64/MMB_NT256/MMB_LDS_STRIDE72 cannot simply be changed: SMALL/native/down must remain untouched. A private IQ2-only helper would require all of these mechanical adaptations:

- BK32/NT512/stride40, wave coverage (256/32)*(128/64)=16.
- Four lanes per IQ2 output row: row=tid/4+i*128, two row groups/thread; group=ks&7 and block=ks/8; grid-byte index il=tid&3. Original d/nibble/sign association is retained exactly.
- One B uint4/thread: query=tid/4, off=(tid&3)*8. Existing BN*8/NT formula and c>>3/off&7 logic are specifically BK64 and would otherwise read/store beyond the intended K32 packet.
- Extend the short-A and ascending paired-K16 helper guards to this exact shape; current BM==128 guards otherwise select different fragment liveness/unrolling. Preserve one G/U fragment pair at a time.
- BIG grid X becomes2304/256=9 rather than18. BN128 descriptors, threshold65, row ownership and route maps remain unchanged; all native and SMALL launches stay original. H2304 has no M tail at256.
- Epilogue staging switches from Bs to Ag under the existing capacity test: Ag20,480B accommodates16waves*1024B=16,384B. All tail/inactive waves must still execute the paired store barriers.
- Current wrapper's DS4&&BM==128 launch-bounds exception must be considered explicitly: retaining its generic minimum2 for a512thread CTA imposes a different occupancy target. A one-CTA resource target must not be confused with a blind register clamp.

## Net delivery/instruction budget for K5120

Per thread/output wave, matrix work remains5120 issued WMMA. Baseline80 K64 generations become160 K32 generations.

|Population|Baseline|Proposed|Scope|
|---|---:|---:|---|
|Activation global uint4 payload loads|320|160|4 vs1 per generation|
|Activation LDS uint4 payload stores|320|160|Same unique cooperative staging|
|Decoded IQ2 G/U values|5120|5120|Codec work not removed|
|G/U grid/sign lookup packets|640|640|Eight decoded values/packet|
|G/U decoded LDS uint4 stores|640|640|Unchanged codec destination work|
|B matrix-fragment LDS uint4 reads|2560|2560|Eight per K16|
|G/U fragment LDS uint4 reads|2560|2560|Short-A schedule retained|
|K-loop/init CTA barriers per wave|161|321|Initializer plus two per generation|

The epilogue contributes another16 barriers per wave in either shape, so total source barriers rise177→337. These are source-level vector payload operations, not exact emitted instruction counts. The original complete ATT has0.56484 VMEM entries/WMMA; activation input loads account nominally0.0625 of that. Halving this part removes0.03125, only about5.5% of VMEM instruction entries, not half the total. Saved activation addresses/stores may help latency, but doubled stage-loop/barrier population works against them. The dominant IQ2 grid/sign/scale/RNE work, all WMMA and fragment delivery persist. An exact new ISA census would be needed to quantify actual address folding, half packing and barriers; per-wave stall totals are not device-wall fractions.

## Resource feasibility, not achieved occupancy

LDS=(2*256+128)*40*2=51,200B, below64KiB/workgroup. Two groups also fit the retained128KiB/WGP necessary LDS limit. One512thread group has16waves, four per SIMD under the four-SIMD/WGP model. That equals the waves in two old256thread groups, not an automatic occupancy gain.

Nominal long-lived raw payload shrinks: IQ2 G/U packet+half arrays about20→10 words, B payload+row IDs20→5, while accumulators128 and fragment operands48 stay. Applying these25-word savings to old253logical VGPR suggests roughly228logical before new addressing/compiler effects; this is NOT a compiled prediction. It is still above the<=192 allocated class required for two16wave groups/eight waves per SIMD under1536registers/SIMD. A single16wave group could preserve the old two8wave-group resident-wave budget; actual allocation/WGP mode/zero private storage must be checked. No achieved-residency claim follows.

## Decision pending new full profile

Mechanically coherent and not already tested, but current source budget does NOT support it as a2x GU or major whole-engine strategy. It removes half the cooperative activation requests, a small part of total emitted work, while leaving codec/matrix/fragment work intact and doubling stage barriers. Existing evidence does not prove these particular canonical activation requests, rather than raw weight-half packing or other dependencies, dominate critical elapsed time. Direct-B waits from ring designs cannot be transferred to the canonical loader.

Do not reject its unmeasured performance, but do not implement from the39.75% tile-byte proxy alone. A specific next full-profile/ATT finding of dominant canonical B-input delivery would justify ONE scoped source/resource gate and matched full production BF16hidden control on actual BIG route shapes (including65–127 tails), with unchanged SMALL/native/down and complete FFN timing. Without that new evidence, no prototype or parameter sweep is recommended. Even a2x BIG-GU improvement has only its measured current BIG-GU wall fraction as an Amdahl ceiling; older196s all-compact-GU fractions cannot be applied blindly to the live run.
