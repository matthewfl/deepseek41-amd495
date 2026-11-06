# Actual188VGPR production fused64 ATT

Capture27006 authoritatively exits0; numerical fixture and decoder complete normally. This is the **actual integrated production consumer**, not the196VGPR prototype or rejected inverse-RoPE epilogue. Entire captured fattn `.text` hash `25c2e17668b9c3f32ecd18a368b0ee7ae01584c4d4c33860c6737000c4f9a3f1` is byte-identical to the qualified private integration code object. Frozen ring-run production DSOs precede old fixture RUNPATH. Snapshot/host command identity is retained in `plan.json`; captured object has the integrated10-argument symbol.

Dispatch15 is the first consumer, T2048,H64,D512, raw128+selected512, ratio2 compressed backing65536, head-major Q, forward+inverse RoPE. Synthetic causal selected IDs are the already-qualified fixture subset, not model-captured IDs. Actual WG512/grid1,048,576threads =2048CTAs. SDK allocated resources192VGPR/57,856LDS/private0 correspond to metadata logical188VGPR/28SGPR/57,632LDS/private0. No occupancy conclusion follows solely from either table.

All full output/FP64/strides/partial and empty selection/owned replay oracles pass;4captures/8replays/0fallback. Raw ATT is22MiB-scale under64MiB buffer.408 sampled CU1/SIMD0/SE0 wave files have entry, endpgm, exact decoded=stitched counts and no unknown/codeobject mismatch. Each executes640WMMA and120barriers; aggregate261,120WMMA exactly equals stats CSV. Maximum observed SIMD wave concurrency8 is not whole-device occupancy or a proven CTA count. `analyze.py` regenerates all integrity, instruction and PC results from immutable raw artifacts.

## Specific current dependencies

|PC|Wait|Hits|Sampled stall/hit|Source interpretation|
|---|---|---:|---:|---|
|0x49298|vmcnt0|15,912|417.62|First selected-ID lookup/validation before payload0|
|0x49388|vmcnt0|15,912|1044.34|Second selected-ID lookup **also drains already-issued payload0** before payload1|
|0x49678|lgkmcnt3|16,320|280.31|Cross-wave F32 partial-score reduction, not a KV global request|
|0x49c0c|lgkmcnt0|16,320|219.94|PV next V-fragment LDS load directly before its WMMA|
|0x49460|lgkmcnt0|16,320|199.72|QK next K-fragment LDS load directly before its WMMA|

Other0x49600..0x49940 score-reduction waits repeat the scalar F32partial+validity LDS dependency across eight scores. All per-PC sampled units are overlapping wave-instruction accounting, **not wall fractions, DDR latency measurements or removable wall time**. Kernel-trace16.580ms is profiler-context duration, not a new benchmark.

The exact avoidable serialization is visible in the emitted code:

```
0x49270 global_load_b32  ... selectedID0
0x49298 s_waitcnt vmcnt(0)
0x49300 global_load_b128 ... packet0
0x4936c global_load_b32  ... selectedID1
0x49388 s_waitcnt vmcnt(0)       # also waits packet0
0x493dc global_load_b128 ... packet1
0x493f0 ds_load_b128 ...         # current-stage QK fragment
```

Source `fetch` has1024 packets/512 threads, so each thread loads two uint4 packets. With `ch=tid+i*512`, both have `key=ch%16`; they differ only by256 dimensions. Therefore both ID addresses/validity checks are identical, but the compiler reloads that ID and inserts the second all-VMEM drain. The prefetch is nominally before current WMMA, yet these waits defeat part of its intended packet parallelism. A single selected-ID lookup/validation outside the two-packet unroll could remove a duplicate load and the observed premature drain. It must retain raw versus compressed identity, bounds/masks, packet byte offsets and exact F16 payload. This is a measured compiler dependency target; no2x prediction follows.

Other bottlenecks remain even if this fix works. Each40-stage wave executes8QK+8PV WMMA, with four-way Dpartial reduction and120CTA barriers. QK fragments are loaded just before an accumulator-dependent WMMA; PV has independent outputs but still just-in-time LDS loads. Decoder entries per observed WMMA are14.225 otherVALU,4.0LDSloads,1.3125LDSstores,2.406waits and0.1875barriers; dualVALU counts one decoded entry. These are instruction counts, not throughput or cycle fractions. No new LDS schedule, geometry, padding or union variant was tested here.

The updated full-run ring result466.407TPS remains independent. Its1.394million dispatch reduction but only~0.4% overall improvement is evidence against scaling tiny-component speedups directly to the server. The fused consumer remains the81.631s source-profile priority; this ATT only identifies a causal next discriminator, not an achieved serving gain.

## Completed discriminator

The [qualified ID-hoist control](../fused64-id-hoist/README.md) removes the duplicate ID read/premature packet drain with unchanged resources and bit-exact outputs. Complete operator timing20.228→20.240ms shows no reliable gain, with candidate variability retained. The trace identified a real dependency but did not prove it was exposed on the whole-device critical path. No further geometry/load variant follows from these wait populations alone; the candidate remains unintegrated.
