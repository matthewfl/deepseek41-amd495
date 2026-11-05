# Attention architectural audit: fusion is not yet a measured solution

Source/existing-profile only; no GPU/build. Full128K profile: Qpack14.802s, QK55.034s, softmax20.350s, PV45.381s, other attention12.737s, total148.304s. Even2× all attention saves74.152s, raising388.24TPS only to410.80TPS under additive bounds. This is a component opportunity, not a1000TPS strategy alone.

## What the closed fused comparison actually tested

`docs/evidence/prefill-two-pass-2048` actual operator ABBA: old fused44.111/43.256ms versus integrated four-pass32.384/32.134ms,1.354× operator speedup. Both use matrix instructions, not scalar versus WMMA. Old kernel is `fattn.cu::ds4_flash_attn_d512_streaming_wmma_kernel<2,true,true,16,1>` (production PAD variant where enabled). It keeps Q fragments, stages16selected KV rows, partitionsD512 across16waves, computes partial QK scores, writes them to LDS, reduces16wave contributions per score, then runs online max/exp/sum and rescales every persistent output accumulator. This repeats for40key blocks, twice for two16-head groups, with several CTA barriers and LDS exchanges per block. It has genuine KV reuse between QK/PV and Q residency; their presence was not sufficient to compensate for this schedule.

The winning `fattn-ds41-two-pass.cuh` has QK64heads×64keys,128threads/fourwaves, eachwave's32×32 score tile fully reducesK512 through8K64 stages, four independent WMMA accumulators. No cross-wave partial-score sum. PV64heads×64dimensions uses fourwaves/four accumulators and10key64 stages; global key-major packets explicitly transpose into dimension-major LDS. Eachstage loads512 aligned16B packets, synchronizes, executes16 WMMAs/wave, synchronizes. Both kernels use18432B LDS. Full-row softmax is a separate kernel, once per head/query; no repeated online accumulator rescaling. Hence another16-key online fused kernel repeats an already closed architecture, not an unexplored FlashAttention claim.

## Where reuse is missing, with scope

For one2048-query operator, H64/S640/D512: QK useful85.899GF and PV85.899GF. Scores are335.544MB F32, probabilities167.772MB F16. Their global write+read sum is1006.633MB, plus denominator and packed-Q overhead. Eliminating these bytes is not equivalent to eliminating their time: fullsoftmax arithmetic and final normalizations remain.

QK launches10key CTAs/query. Each rereads the same64×512 packed query matrix, so logical Q operand traffic is10×134.218MB=1342.177MB/operator before cache. Each CTA stages all64heads together, already sharing a selected key tile across thoseheads; headreuse is not wholly absent. Acrossqueries selections differ and chronology/visibility differ, so there is no free multiquery denseGEMM without selected-row grouping/correct masks. PV launches8dimension CTAs/query: probabilities are logically reread8times, while eachCTA reads a distinct64-dimensional KV slice. The same selected-row IDs are recomputed/reloaded inside eachstage. A sorted/fullphysical-KV copy acrossallqueries would be an additional large gather owner and cannot be assumed traffic-free.

The calibrated representative attention GCEA receipt (`attention-index-stage-budget/attention-GCEA.json`) measures actual downstream requests, not proved physical DDR equivalence. Softmax335.556MBread/167.702MBwrite; PV1273.564MBread/267.709MBwrite. Do not infer unsaturated pipeline or2× potential from those totals alone. The~1GBscore/prob intermediate reduction is meaningful but not enough by itself to explain low useful dot TF/s.

## Existing instruction evidence

`docs/evidence/attention-qk-att` captures existing QK, CU1/SIMD0,32MiBbuffer,112VGPR/18432LDS/scratch0. Largest observed wave stalls:

- PC0x3a28 vmcnt0:41,589,766 stall,32,512hits, KVpacket→LDSstore.
- PC0x3af8 vmcnt0:29,456,806 stall,32,512hits, selected ID→KVaddress.
- PC0x3a7c vmcnt0:23,508,781 stall,32,512hits, packedQpacket→LDSstore.

Source repeats selected_row within packet loop/K64slice; ISA establishes dependent staging before the WMMA block. These are sampledwave quantities, not exclusive whole-device idle or additive wall fractions. No matching old-fused ATT was found; the1.354× comparison cannot be causally partitioned into barriers/registerpressure/onlineexp from source alone. Prior padding, scalar/vector loader and queue-overlap controls are not evidence that every deeper tile pipeline fails.

## One architectural hypothesis and one discriminator

A full-row-softmax, head-tiled on-chip score/prob kernel is distinct from oldonlinefusion:16heads×640F32scores consume40960B LDS; a64key×64dimension operandstage consumes18432B, subtotal59392B before denominators/control. This can avoidglobal score/prob materialization and repeatedQloads, but leaves little LDS, adds fourheadtile KVpasses instead of sharingall64heads, retains substantial outputaccumulators and must preserve currentsoftmax reduction/F16probability boundary. It is a *tradeoff to investigate*, not an implementation recommendation or a2× forecast. No newprecision, online denominator order or hiddenapproximation is authorized by this audit.

Before choosing it, take ONE ATT of the existing `pv_tiled` in the same frozen2048/128K fixture, with existing exact output/FP64checks and existingGCEA receipt as context. Select firstPVdispatch by exactsymbol, verify128threads/18432LDS/scratch0 and adequate fullwavecoverage. Classify topPCs into selected-ID→address, KVglobal→transpose/LDS, LDS→WMMA, WMMAissue and barrier. If operandgather/transposes dominate observeddependencies, firstarchitecturaltarget is reusable selected-KV staging/address schedule (without pretending global bytes vanish); if matrixissue/LDSdelivery dominates, retainingfullscores may simply increasepressure and the currentfusedrejection is more relevant. Do not sum observedwave stalls into globalidle, derive performance from profiled duration, or launch anothergeometry/padding sweep. Parent schedules execution if desired; this audit performs none.
