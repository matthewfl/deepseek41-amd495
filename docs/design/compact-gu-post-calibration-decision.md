# Compact GU decision after issue-counter calibration

Source and retained complete ATT only. No new source variant, build, GPU run or queued job. SQ work-cycle calibration counts issued WMMA work; it is not a matrix-busy ratio and does not establish spare compute capacity.

## Dependency chains and scheduling evidence

Canonical `mmb_tile_gemm_glu` prefetches next raw IQ2 codes/half scales before current matrix work. Its decoder chain is raw code→grid-byte extraction→global64bit grid lookup; auxiliary bits→sign-table lookup; half scale/nibble→F32 scale; eight magnitude conversions/products/signs→software BF16 rounding→packed LDS store. Current matrix delivery loads four B fragments and one G/U fragment pair, then alternates gate/up WMMA across sixteen independent F32 accumulator chains per K16. Decode and matrix fragments are already shared across128 query columns.

Complete canonical ATT:24 observed waves/122,880WMMA,12.590625 other-VALU entries/WMMA. Its aggregate wait population contains1,550,420 LDS-only and4,510,517 VMEM-or-combined overlapping stall units. These are NOT device-wall fractions or attributable free cycles. The largest pre-WMMA half-register packing drains were actually removed by the raw32/SROA control, yet warm uniform/hot speedups were only about1.018x/0.993x. Reordering gate/up or waiting on G before U removes no grid/sign/RNE, WMMA or fragment instructions; no retained trace establishes a large independently removable residual population there. Existing j-outer B prefetch was slower; sustained removal of all loop LDS operands in the separate delivery diagnostic was only1.071x. That diagnostic is not a production upper bound, but it rejects assuming LDS wait counts are wall savings.

No next gate/up scheduling prototype is justified from these observations. They do not establish kernel optimality or a hard hardware roof. The failed mixed-instruction replay attempt emitted8.375 packet VALU/WMMA rather than12.591 and was correctly stopped without GPU execution; it supplies no issue-only roof either.

## Repeated codec work is real; persistent CTA alone does not remove it

The85 selected valid routing histograms contain24,744 compact BIG128 query tiles across10,137 compact BIG expert observations (threshold65), carrying2,584,804 of2,872,707 compact routes. Ideal once-per-expert decoding would remove59.03% of these BIG tile-decode repetitions; pairing query tiles would remove38.22%. These selected bands are not a whole-run census, and repetition fraction is not a measured codec-time fraction.

A BM128 expert G/U full-K panel is337,920B encoded or2,621,440B BF16, larger than64KiB/workgroup LDS. Keeping an ordinary CTA alive for the next N tile still rereads/redecodes K unless it keeps that panel somewhere. Holding it as registers additionally needs about330 compressed words/thread, before128 accumulator words. Keeping two N outputs live doubles accumulators or redistributes work: this is the wider-BN/resource tradeoff already considered/tested, not free persistent reuse. Prior BN256 negatives remain relevant but do not prove every new architecture fails.

A K-major persistent loop can decode one K64 tile then visit multiple N tiles, but must spill/reload their two F32 accumulator planes between K steps. Each BM128/BN128 G/U accumulator state is131,072B;79 store+reload boundaries add20,709,376B/tile and about0.9875 vector memory instructions/WMMA, versus canonical totalVMEM0.565/WMMA. It also introduces F32 partial-result ownership. Those are logical transfers/instructions, not DDR; cache residency cannot make their issue/dependencies free. This is not a supported substantial gain, particularly after exact BF16 expansion/table/ring controls failed complete-operation timing.

## Activation alias proposal is already covered

`docs/evidence/iq2-activation-working-set` is the retained stronger control:336 compact experts/2.044GB weights,8192 identical BF16 input rows, unchanged canonical kernel, full226MB hidden bitexact. Scattered input addresses→row0 achieved1.035x warm despite53.25% fewer EA requests. The more recent weight alias control achieved1.112x despite95.6% fewer read requests. These cover optimistic operand address reuse without changing codec/matrix arithmetic. Row0 additionally improves coalescing/broadcast; a new identical-panel alias test would separate that confound but is not decision-changing evidence for a major gain. It was withdrawn before source generation/compile/GPU.

## Next decision

There is no currently justified large-gain compact-GU prototype or new alias measurement. A codec-reuse architecture needs a measured separable issue/dependency cost and a representation/accumulator schedule that removes it without comparable selection, memory or synchronization work. A faithful same-resource production-opcode/dependency replay could still discriminate issue competition, but only after static equivalence/resource gates succeed; arbitrary arithmetic padding would not answer it. Use the newly completed full-system profile to choose the next largest supported component/control. Any future GU speedup s saves at most T_BIG*(1-1/s) if only BIG changes; the59% repetition count must never be inserted as a59% kernel-time saving or projected to1000TPS.
