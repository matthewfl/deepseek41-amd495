# Single-query64-head fused: material matched local gain

One architecture control, not a geometry sweep. The former64column CTA now owns one query×64heads: four parallel16head groups, four dimension128waves/group,512threads. It directly reads original raw bounds/selected IDs/counts, no union/membership/builder,40key16stages for full640valid keys. Key-first single latent packet feeds both K and V LDS. F16packedQ/KV/probabilities; F32partials/scores/max/den/output. Scoped QK/PV scheduling fences retained. This is distinct from old16Dwaves processing headgroups serially.

Actual196VGPR/38SGPR/57,600LDS/private-spill-scratch0. The≤192two-CTA premise was **not** attained; no clamp or occupancy assumption. Matched consumer native instruction words equal the resource object. Numeric compile57784/GDB5009 and matched compile78806/GDB14622 all normal0, sharedflock released.

All7 small actual-pair/single/odd-query-tail/partial/raw-only/logitstress/sinkdominated cases compare every output against CPUglobalF16P and fullFP64. Worst fullFP64NMSE4.247e-8,maxabs1.749e-5; highsink1000 yields zero.512query controls compare16,777,216outputs/case against exact current production two-pass helpers, plus independent32FP64 spots.

|Actual64K selection source|Production3pass ms|Singlequery ms|Speedup|Fulloutput NMSE/maxabs|
|---|---:|---:|---:|---|
|Lowunion stream3/source2|5.956008|3.694715|1.612035|1.908e-8 /2.176e-6|
|Highunion stream2/source14|5.718095|3.537392|1.616472|1.887e-8 /1.902e-6|

Four alternating~150ms HIPevent windows/arm, all logged. **Legacy log field `candidate_with_GPUunion_ms` is inaccurate in single-query mode: it contains only the direct consumer; no GPUunion executes.** Likewise generated original plan's group2 contract is superseded by the recorded source/macro/thisreceipt. Common head-major F16Q, latentKV, sinks and F32rawcontext, with Qpack and output inverseRoPE excluded **both**. In this mode unused diagnostic union owners remain allocated but untouched; total coexisting owners332,180,736B is honestly charged, not production admission.

These local results do not yet prove actual GGML dispatch/Qpack/inverseRoPE/capture integration or model quality. A naïve extrapolation123s current three-pass attention/1.61 suggests~47s saving if every call transferred; full-run histories/adapters/fallbacks differ, so this is a conditional budget estimate—not goal completion or servingTPS. The1000TPS goal is still far away. No default enable or model reload is part of this receipt.
