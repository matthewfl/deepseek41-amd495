# Group-two exact-neighborhood GEMM control design

Source-only while the actual selection capture is live; no payload read as finalized and no build/GPU. This is a conditional experiment specification, not an approved production path or expected speedup.

## Work and identities

Group two chronological queries **from one stream**. Each has128 raw sliding-window rows plus512 selected compressed rows. The adjacent raw union is129 rows if both windows are full; its causal membership differs by one oldest/newest row. Keep raw identities separate from compressed identities: a compressed representation and a raw token are not interchangeable even if they describe the same time. Deduplicate only exact backing-row/storage identities within the same bank/version. For independently selected512 sets, compressed union Uc is512..1024; total union U=129+Uc is641..1153. Preserve duplicate occurrences if an operator input ever contains them: attention multiplicity must not be silently deduplicated.

For each original ordinal k in0..639, create map[q,k]→union index. Raw ordinals stay in original chronological order; compressed ordinals stay in actual published selection order. Membership[q,u] is true only for that query's valid input rows and causal frontier. Do not use the later query's frontier for both. The immutable snapshot/row owners must remain live through pack, QK, softmax and PV. No KV/indexer write is reordered by this read-only adapter.

## Matrices and precision

* Q remains the existing `pack_q` F16 output after the same F32 RoPE calculation. Re-layout only: `Q[128,512]`, row=q*64+head. Do not substitute BF16.
* Gather exact original F16 KV rows once: `Kunion[U,512]`, padded rows zero. Values are the same latent KV representation used by both QK and PV; no dequantization or new activation rounding.
* QK: F16 Q×F16 Kᵀ, **F32 accumulation and F32 score output** `[128,U]`. Apply the same scalar attention scale once after the dot. Current `qk_tiled` already shares one K row across64 heads; only cross-query reuse and doubling the head/query matrix dimension are new.
* Safest softmax adapter gathers the union scores through map[q,k] into the original F32 `[2,64,640]` order, writes invalid ordinals -INF, then calls the unchanged sink-aware F32 max/sum and F16 exponential conversion. This preserves original max/sum traversal and per-head sink inclusion. Do not normalize/round P early. A fused masked-union softmax is a later numerical control: zero entries/permutation can change F32 reduction order.
* Scatter those F16 unnormalized exponentials into zero-filled `Punion[128,U]` using the inverse membership map. If multiplicities exist, this scatter needs explicit occurrence handling rather than racing stores.
* PV: F16 Punion×F16 Kunion, **F32 accumulation and F32 output** `[128,512]`; divide by the original F32 denominators and apply the same output inverse-RoPE and layout. No BF16 output boundary is introduced.

A vendor path must actually support both mixed-output GEMMs (F16 A/B, F32 accumulate, F32 C/D), the required layouts/strides and graph-capturable workspace. BF16/BF16 or F16-output library timings are not this control. Reassociation of dot products still changes F32 results; full baseline comparison plus independent FP64 spots, partial/empty masks, sink-heavy heads and disabled RoPE remain mandatory. Precision preservation is not a claim of bitwise equality.

## Packing, launch and owner costs

Per group, padded U'=ceil(U/tileK)*tileK: gatheredKV=1024U' bytes; scores=512U'; union P=256U'; maps5120B; original-order score/softmax owners remain327680B+163840B for both queries, plus Q131072B and denominators512B. These are explicit simultaneous-owner upper components, not automatically additive production floor; scratch can only alias after its last consumer is fenced. At U'=896 the extra gatheredKV is896KiB/group:1024 groups would be896MiB if materialized for a full2048 band. A bounded slab avoids that aggregate but adds batching/fences and may hurt utilization. Current240.25MiB attention scratch does not authorize this new owner.

Each unique gathered row costs1024B read+1024B write before GEMM; both matrix passes reread it through cache. Include all union construction, maps, gather, score gather, P scatter/zero, workspace and inverse-RoPE in the measured interval. No claim that fewer logical KV rows means fewer DDR transactions: existing CTAs already exploit cache.

Do not issue1024 tiny host GEMM calls per2048 band. Variable U requires a real grouped/bucketed batch or a dedicated ragged kernel. Uniformly padding all pairs to1216 costs1.9× current dots, even for highly overlapping pairs. A fixed bucket must have a measured bound plus exact outlier fallback; pair bucketing/output permutation adds owners and work. This scheduling requirement is part of feasibility, not a free vendor-GEMM assumption.

## Break-even before writing kernels

Current full valid pair work is167.772MF across QK+PV. Union work is262144*U' FLOP, so arithmetic amplification A=U'/640. The historical4K compressed union754.99 plus raw129 would give U≈884, U'=896 at64 alignment, A=1.4. This is only an illustration; actual64/128K captures must supply the distribution. At min/max64-rounded U', amplification is1.1..1.9.

Current selected QK/PV issued throughput is7.597TF/s,22.613ms per2048 call. Ignoring ALL adapter costs, a union implementation needs throughput>A*7.597TF/s merely to break even, and >2*A*7.597 to halve QK/PV. At A1.4 those thresholds are10.64/21.27TF/s. To meet the optimistic whole-attention half-budget requiring2.571× QK/PV acceleration, it needs27.34TF/s; retaining other attention paths raises this further. None is established for these F16/F32 ragged shapes. Small rectangular dense measurements are proxies, not a universal ceiling.

Thus group two is a plausible **matrix-efficiency discriminator**, not yet a credible promise to halve the stage. First consume finalized actual selection captures; compute compressed and raw unions separately, actual tile-rounded amplification, reuse, p95/outliers and source-family dependence. Reject a large implementation if measured distributions and a small matched F16/F32 grouped-GEMM control cannot beat the above break-even after gather/mask/scatter. Preserve original attention as fallback and do not reduce selection or precision.
