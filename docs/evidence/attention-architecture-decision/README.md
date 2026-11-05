# Attention architecture decision after the450.375TPS full run

Source/profile audit only: no build, GPU work or new kernel. The completed four128K run has150.958s attention-family time within1164.114s wall. Family durations are not independently removable wall time. Halving the entire attention family would save at most75.479s under a serial-critical-path assumption: about481.6TPS, not1000TPS.

## What actually runs

The committed [selected-kernel census](../four128k-post-profile-comparison/selected-kernel-audit.json) records4540 calls each at T2048:

|Pass|Family seconds|Actual geometry|
|---|---:|---|
|Q pack|14.718965|64heads×512dims/query, F32→F16, maintained RoPE|
|QK|54.438489|10 key64 CTAs/query,64heads×64keys, K512|
|Full softmax|20.828813|64rows/query,640scores, F32 reduction/sink, F16 exponentials|
|PV|48.228794|8 dimension64 CTAs/query,64heads×64dims, K640|
|Other attention paths|12.742939|Family remainder, including non2048/fallback work|

Source: `runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn-ds41-two-pass.cuh`: `selected_row` lines8–12, `qk_tiled`34–77, `pv_tiled`78 onward. QK already loads each key tile once into LDS for all64heads. PV grids dimension tiles fastest, so neighboring CTAs reuse the same probability/query neighborhood through cache; the previous query-fast raster defect is fixed. No proposed head-sharing improvement should pretend this reuse is absent.

Late128K source-model layers2–19 use ratio2 compressed backing65536; layers20–39 use ratio1 backing131072; layers0–1 have no compressed history. A final2048band starts129024: compressed frontiers advance64512→65536 or129024→131072. Each ordinary full query sees128 raw plus512 selected compressed rows, not the whole backing. Actual production raw backing is2176 rows for a2048band, including one earliest unused row; each query still sees128. Synthetic2175-row backing is equivalent visible work, not byte-identical ownership.

Full valid issued dots per query are `4*64*640*512=83,886,080 FLOP` for QK+PV,171.799GF/call; these are issued rectangular dots, not a claim that every query/layer has640 valid keys. There is no64head or512dimension padding. Invalid selections/raw tails still execute640-slot matrices then mask; late full queries have all640 slots valid, so this does not identify removable late-context arithmetic. Exact full-run valid-vs-issued amplification cannot be recovered from kernel grids alone; causal plan useful FLOPs and source masks are distinct scopes. Across these4540 calls, issued QK/PV arithmetic is0.779967PF and measured family rate about7.597TF/s, not a hardware roofline.

## What existing evidence rules out

* [QK raw prefetch](../qk-raw-prefetch/README.md) hoists IDs and overlaps next K64 payload before current WMMA, exact outputs: only1.45% whole-attention improvement. It addresses the real selected-ID wait; do not propose it again.
* [PV ATT](../attention-pv-att/README.md) finds dependent ID→KV and probability loads; [qualified packet prefetch](../attention-pv-prefetch/README.md) removes the serial staging pattern but improves whole attention only5.34%. Those sampled stalls are not wall fractions or a2× opportunity.
* [GCEA](../attention-index-stage-budget/attention-GCEA.json) for one late ratio2 case measures3.209GB read+0.906GB write over pack/QK/softmax/PV. These are downstream requests, not calibrated physicalDDR. Scores/probabilities are substantial, but cache/coalescing already reduce naïve tile-source traffic.
* Original small-tile global two-pass, repeated-Q-conversion, scalar loaders, wrong PV raster and padded/fused online variants are superseded controls. The local full-score fused prototype was near tie and streaming fused was slower; simply removing global scores is not an untested winning design.

The half-stage target is75.479s. For an explicitly optimistic **four-pass-only** comparison that assigns the12.743s remainder zero cost, fixed pack+softmax35.548s leave39.931s for QK+PV versus102.667s now (2.571× required); eliminating pack+softmax instead permits75.479s QK+PV (1.360× required). These are relaxed budgets, not complete-family closure. Retaining the actual remainder reduces those QK/PV budgets to27.188s (3.776×) and62.736s (1.637×), respectively.

Even eliminating **all** pack and softmax cost saves35.548s, only23.55% of attention. With remaining paths unchanged, halving the family still needs39.931s additional QK/PV savings. At unchanged pack/softmax/other cost, QK/PV would need roughly3.77× acceleration to halve the family. A new mechanism must address matrix efficiency and operand reuse, not merely another staging wait.

## One conditional larger direction; evidence gate before implementation

The distinct candidate is **same-stream neighboring-query sparse-union GEMM**: group actual neighboring queries, construct exact union of selected compressed rows plus causal raw membership, tile `(queries*64)×union` QK and PV, mask each original neighborhood exactly, preserve F16 Q/P and F32 reduction/output policy. This offers larger matrix dimensions and shared KV delivery, with real costs: union construction/packing, per-query masks, added rectangular dots, scratch/admission and changed reduction geometry. It never shares unrelated streams' KV.

Existing [short-context capture](../selected-id-overlap/README.md) gives group2 union754.99,1.475× compressed-dot amplification and1.356× ideal compressed-row fetch reuse. It is a4066-token historical capture, **not**128K proof; raw128 windows are excluded. Group4 doubles dot work. Dense20TF/s divided by1.475 is only13.56 effectiveTF/s as an illustrative proxy, not a guarantee and not automatically enough to halve attention. Existing random selections cannot answer real overlap.

Minimum next evidence is bounded diagnostic capture on an already-planned real run:512 consecutive final512 selected IDs/query at late64K and128K for each distinct source, after publication and graph fence before reuse (1MiB/source/window); record positions, ratio/frontier, source layer/request, strides, full hashes. Include raw windows analytically, compute group2/4 total valid-union amplification and row reuse, p95/tails, and source changes. No full model startup solely for this hypothesis. A model-free union control is justified only if the actual arithmetic/memory tradeoff supports a substantial bound. Keep union building, packing, softmax and PV in its measured interval and charge every owner.

If late overlap is poor, there is presently **no evidence-supported halving candidate**. A small ATT of current production QK/PV with actual captured late selections would then discriminate fragment/WMMA issue versus operand delivery; existing random-ratio2 ATT is insufficient to assign whole-run wall causes. Do not launch another geometry or prefetch sweep while waiting for this evidence.
