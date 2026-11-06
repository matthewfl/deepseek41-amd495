# Four16-head CTAs: source/resource gate

Reject a build of this exact split for now. It leaves the large KV staging buffers in every CTA, so the smaller CTA still admits only two groups per WGP. Each group has one quarter as many waves. It therefore reduces the necessary resource-bound resident wave count rather than increasing it, while quadrupling KV staging and selected-ID source requests. No matching prior128-thread/16-head control was found in the maintained fused64 preparation scripts, source or evidence searched; this is a source rejection, not a duplicated negative timing result. No build/GPU execution was performed.

## Exact proposed mapping

Current `ggml-cuda/fattn-ds41-fused64.cuh::kernel` near238 uses512 threads,16 wave32 groups and four head groups of16 heads. Each head group has four dimension-partial waves, each owning128 of512 query/output dimensions. The proposed split changes `HPB=4` to1, launches four128-thread CTAs per query, obtains `query=blockIdx.x/4` and `head_base=16*(blockIdx.x%4)`, and retains the same four partial waves in each CTA. Only head indexing changes; raw/selected identities, original key order, four-partial score sum order, F16 probabilities, F32 accumulators and online-softmax updates must stay intact.

This is distinct from full-D-per-wave attention, two-pass/global-score attention, earlier online16-key controls and neighboring-query union GEMM. The current production [ATT receipt](../evidence/current-production-fused64-att/README.md) authenticates the relevant188-logical-VGPR implementation, not a different196-VGPR prototype.

## LDS prevents the proposed occupancy benefit

The current arrays have the following static sizes; only the cross-wave partial-score array shrinks with head groups:

| Source allocation | Current64 heads/512 threads | Proposed16 heads/128 threads |
|---|---:|---:|
| `s_k[16][520]`, F16 |16640B|16640B|
| `s_vt[512][24]`, F16 |24576B|24576B|
| `s_x[4*HPB][1][32][8]`, F32 |16384B|4096B|
| `s_valid[16]`, u16 |32B|32B|
| Logical sum |57632B|45344B|
|1024-byte allocation rounding |58368B|46080B|

The current SDK receipt reports57856B rather than a1024-rounded58368B; use actual dispatch metadata for its byte identity and1024-granule arithmetic for the retained necessary WGP allocation model. Either figure permits two, not three, current groups. The proposed46080B also permits only two: `3*46080 = 138240 > 131072B/WGP`. Even its unrounded45344B exceeds the three-group limit. Per-thread register savings cannot change that LDS bound.

This proposal specifically has128 threads/four waves per group. In the four-SIMD WGP model, two current512-thread groups give32 waves/WGP, eight waves/SIMD. Current192 allocated VGPRs×eight waves=1536 normalized VGPRs/SIMD, consistent with the observed peak eight sampled waves. Two proposed128-thread groups give only eight waves/WGP, **two waves/SIMD**. The16-slot hardware wave limit and ordinary workgroup/thread limits do not prevent either necessary configuration; LDS is the restrictive candidate resource here. These calculations are not actual scheduler residency measurements.

The source also does not predict a per-wave VGPR reduction. Each wave retains the same64 query-fragment words,64 output-accumulator words and QK/PV temporaries. Cooperative fetch has1024 `uint4` packets per key16 stage. Dividing them over128 threads instead of512 increases `kLoads` from2 to8, nominally growing the prefetched `rk` payload from8 to32 words/thread, plus validity temporaries. Actual register allocation is uncompiled, but assuming a smaller thread count automatically reduces per-thread188 VGPRs is incorrect.

## Equal math, more operand delivery

For a full640-key query, each of16 total waves still performs640 native WMMAs (eight QK and eight PV per key16 stage), totaling10240 instructions/query. Splitting does not create new independent accumulator chains: it redistributes those same16 waves across four CTAs. Source barriers remain three per key16 stage per wave,120 per wave at640 keys,1920 wave-barrier participations/query. Each individual barrier involves fewer waves, so shorter straggler waits are possible, but there is no reduction of barrier phases or four-wave QK partial-score dependencies.

| Per full query, source-lane scope | Current | Proposed |
|---|---:|---:|
| CTAs |1|4|
| Total threads |512|512|
| Total waves |16|16|
| Native WMMA instructions |10240|10240|
| Packed-Q reads |131072B|131072B|
| F32 output writes |131072B|131072B|
| KV payload reads, full640 valid keys |655360B|2621440B|
| Selected-ID source occurrences, full512 compressed keys |131072B|524288B|
| KV LDS publication and V transpose work |1×|4×|

KV bytes count the global staging payload, not fragment LDS reads or physical DDR. All four CTAs stage each same512-dimensional key, although each computes only16 heads. Inter-CTA cache reuse could reduce downstream traffic but does not eliminate the extra VMEM instructions, address/ID checks, LDS stores and transpose work. No ownership-free cache-hit assumption is justified. For partial/invalid selections, use0..640 valid payloads rather than manufacturing a full-window average; the factor-four duplication applies to whatever valid rows each query actually has. Packed-Q, output and whole-operator Q-pack/inverse-RoPE stages otherwise remain unchanged.

## Current trace constraints and decision

Current ATT identifies just-in-time QK/PV LDS fragments and cross-wave score reduction as real dependencies, but its sampled stalls are not device-wall fractions. This split retains those exact per-wave arithmetic dependencies. It might reduce synchronization delay across independent head groups, but provides neither a source work reduction nor the claimed extra residency; it instead trades eight possible waves/SIMD for two under the retained resource model. The prior duplicate-ID control already showed that eliminating a visible dependency alone need not improve complete-operation time.

For scope, the old current-profile consumer takes80.618s of1054.520s wall. Even a demonstrated1.5×/2× consumer gain would save26.873/40.309s respectively (about2.55%/3.82% old wall), with Q pack, inverse RoPE and fallback attention unchanged. Neither gain is predicted here. The source/resource balance gives no credible route to such a component gain for this specific four-CTA split.

**Decision:** no private compile or timing run. A design that also reduces the approximately41KiB fixed K/V staging footprint enough for substantially more resident groups would be a different architectural proposal, with different WMMA delivery/layout costs; it is outside this exact gate. Do not turn this rejection into a head/tile-size sweep or an unqualified claim that all attention architectures are optimal.
