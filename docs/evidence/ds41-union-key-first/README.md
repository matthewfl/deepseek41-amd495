# One causal K/V packet-ownership remap

Only packet ownership changes in both fetch and K/V LDS staging: old `key=ch/64,dim=(ch%64)*8` becomes `key=ch%16,dim=(ch/16)*8`. VPitch24, KPitch520, stage geometry, math, masks, union builder, current production baseline and precision remain unchanged. No padding/swizzle/geometry sweep. CPU proof enumerates all1024 packets: unique complete coverage and16B global/K-LDS alignment.

Illustrative32/64bank word-interleave models predict V fixed-halfword addresses spread from1/2 banks to8/16, maximum lane concentration32/16→4/2; K b128 all-word bank histograms remain unchanged. Actual hardware issue groups,16-bit merging and bank domain are not measured, so these are address properties, not conflict-cycle claims. Global ownership now pairs lane0/16 adjacent16B packets for each key, trading old contiguous512B spans for32B per-key packets.

Resource:193VGPR (old195),28SGPR,57,632B LDS,private/spill/actualscratch0. Matched consumer instruction words equal the fresh resource probe. No register clamp; original≤192two-CTA hypothesis is still not established. Paired numeric GDB79603 exits0 and asserts **bitidentity to the old consumer for all outputs of all7 cases**, in addition to unchanged fullFP64/globalF16P checks. This validates ownership only, not a precision change.

|Actual512query case|Current production baseline ms|New fused+GPUunion ms|Speedup|
|---|---:|---:|---:|
|Lowunion stream3/source2|5.923980|5.539267|1.069452|
|Highunion stream2/source14|5.646862|6.757260|0.835673|

Matched compile23587/GDB89152 exit0. All16,777,216outputs/case finite; fullNMSE1.927/1.895e-8,maxabs≤2.125e-6; FP64spot results identical to old control. GPU union IDs/lengths/membership are independently CPU-exact; construction is charged every candidate invocation. Four alternating~150ms windows/arm, every sample retained. Same shared head-major F16Q/KV, preinverseRoPE rawcontext; Qpack/output inverseRoPE excluded both. Diagnostic coexistence332,180,736B, not production admission.

Relative to earlier separately run old fused8.768/11.142ms, new5.539/6.757ms is a large rescue consistent with the intended LDS-staging cause, **not a matched three-arm speedup or hardware conflict measurement**. It still fails the substantial2× improvement target versus production; lowunion gains only6.9%, highunion remains16.4% slower. No integration, model-quality/TPS claim or next variant. A new trace would be needed to establish which remaining dependency dominates rather than infer it from the earlier old-layout ATT.
