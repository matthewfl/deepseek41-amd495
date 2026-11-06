# Current88.052s outside traced GPU kernels

Current finalized run: `/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1`,1124.100658349s HTTP wall,466.4066aggregate freshTPS. Source/profile-only analysis; no build, GPU run or fullmodel load for this receipt.

`partition_gpu_uncovered.py` unions all660,704 clipped kernel intervals, takes the **global** complement, then intersects each gap with disjoint actual ROCTX leaf scopes. Nested layer markers never double-count prepare/packed/finish. It closes exactly to88,051,635,576ns and each phase closes to independently published host-exclusive minus GPU-union. Same-rank overlap0, one cohort owner hostthread. The JSON retains100largest hole pieces, exact neighboring kernels/dispatches, distributions and largest specific-neighbor populations. Phase-crossing pieces are not independent global gaps.

| Enclosing actual phase | Uncovered seconds |
|---|---:|
|prepare_member|46.791289514|
|packed_compute|23.259202614|
|finish_member|7.533299553|
|layer, outside nested leaves|4.501526966|
|unassigned/outside cohort markers|5.195170319|
|packed_allocate|0.567177340|
|packed_retire|0.129285543|
|packed_build|0.036060150|
|band_gap|0.038623577|
|**Total**|**88.051635576**|

There are10,240prepare markers,1,305packed compute/build/allocate/retire markers,5,220finish markers and2,560layer markers. **No `engram_not_ready` marker exists** in this captured range. That excludes the explicit coordinator early-return wait population here; it does not prove all Engram I/O/copy waits or CPU work absent.

## Largest recurrent populations and exact dependencies

1. **Packed normalization / CONCAT seam:22.042316302s.** There are3,915gaps between the same `rms_norm_f32<1024,true,false,false>` kernels totaling12.602234091s, plus1,305last-RMS→`convert_f32_to_bf16_vec` gaps totaling9.440082211s. These account for94.77% of packed_compute's23.2592s. Packed compute has23.1335s between traced kernels, only0.1118s before its first kernel and0.0139s after its last kernel. Thus broad graph setup/final fence outside the first/last kernel does not explain most of this population.

   Actual builder `deepseek4_graph.cpp:8119–8135` normalizes four members independently and forms `packed_input` as three nested `ggml_concat(...,dim1)` nodes. `concat.cu:340–355` handles these contiguous matrices with **two `cudaMemcpyAsync(D2D)` calls per node**, not a traced concat kernel. The logical nested chain copies2+3+4member-equivalent planes; atD5120/N2048 it reads/writes720MiB in total (six API calls,360MiB source payload) per full four-member packed layer. The graph's final consumer sees one contiguous8192-row normalized plane. This is a concrete dependency compatible with the measured gaps, not proof that every gap is a particular DMA or CPU blit. Kernel trace alone cannot identify those copies' start/end/backing.

2. **Indexer score→selection:9.562486295s** across784gaps for all scorer variants. Of this,700cached-B/F32-query scorer→`k_topk_block_radix_tiles_f32_i32<16>` gaps total9.036372542s. Largest recurrent late example is41.573ms atband126976/layer20/member1. Source `graph.cpp:2310` unconditionally passes `ggml_cont(scores)` to top-k when no candidate restriction result exists. `ggml.c:9880` creates scores as a fresh contiguous F32[logical_rows,queries] tensor. `cpy.cu:644–652` uses asynchronous D2D memcpy for a same-type contiguous CONT. At large frontiers that can copy hundreds of MiB to~1GiB. This is a specific possible explanation of an untraced inter-kernel span; no API/DMA correlation was captured to establish it as the cause.

3. **Finish:4.6708s before first kernel,0.3752s between kernels,2.4873s after last kernel.** Before compute, `deepseek4_finish_adaptive_prefill_layer` fences packed results, builds/binds HCpost, copies FFNoutput and split into persistent inputs; after compute it publishes canonical residual, fences, then `finish_cohort_layer` retires attention/HC/FFN scratch. That retirement calls `deepseek4_release_retry_scratch` and Engram arena release under a quiescent owner boundary. These ranges can contain untraced copies, metadata work and actual driver frees.43–44ms after-last outliers contribute~1.93s above10ms. Do not remove retirement/fences without proving bank/borrowed-owner safety.

4. **Layer-exclusive4.5015s** is mostly no-kernel pieces (4.266s), not hidden dense work. Source includes common admission/version snapshot, metadata context creation, roster preparation/publication diagnostics outside nested ranges, advancing completed members, journal commitment and chunk transitions. Actual source dependencies must remain; temporal attribution alone does not identify one slow function.

5. **Unassigned5.1952s** contains one4.732368s fill→fill gap before normal cohort phases. It is within the HTTP request window, **not six-minute model loading**. Request/bootstrap allocation/CPU work is plausible but not established by these traces. First packed_allocate has a0.536743s cold outlier; every other allocation scope together~0.0304s. Build+retire together0.1653s cannot be a major strategy.

Prepare's46.791s is overwhelmingly between-kernel (44.485s), versus0.7985s before-first and1.5078s after-last. Its full JSON provides the remaining copy/conversion/HC neighbor populations. Frequent~2–4us gaps exist, but the larger source-specific populations above—not raw launch counts—are the useful discriminator. Removing1.394M old copy kernels reduced outside-union only~4.65s; nothing here restores that old launchstorm as a major budget.

## Redundant scores CONT correctness audit (no edit)

The exact/mapped score constructors both delegate to `ggml_ds4_indexer_score_mapped_impl`, which allocates fresh contiguous F32 output. TOP_K has a separate I32 result; `ggml_cuda_op_top_k` treats `src0_d` as `const float*`, and the actual radix tile kernel also accepts `const float*` and writes independent candidates/output. No current source write into the scores input was found. Removing a copy must preserve score-parent dependency, the full score owner through top-k, selected tie ordering, optional diagnostic score readers and other backends. Candidate-block restriction writes a separate ranked tensor and already skips this scores CONT. Binary candidate mode follows a different path and must remain unchanged. The historical comment “mask op stands in for copy below” warrants explicit regression coverage; it is not proof current TOP_K mutates scores. A conditional contiguous bypass is a narrow plausible followup, **not implemented or qualified**.

## Next gate, not a CPU-idle claim

These SDK artifacts contain kernels and markers, **no HIP API or memory-copy activity trace**. “Outside kernel union” includes DMA, CPU/API time, queue gaps, allocator work and profiler overhead. It is not CPUidle, global hardwareidle, power headroom or automatically removable critical path. The global complement caps all such time at88.052s (~7.83%wall); deleting it is not a forecast and still cannot reach1000TPS.

Parent authorized one bounded model-free actual-GGML graph trace next: fourD5120×2048 inputs, the same four RMS+weight nodes and nested3-CONCAT chain, normal mandatory physical provider, pointer-attribute receipts for native/mapped owners, HIPAPI+memorycopy+kernel+markers. Require exactly six D2D calls with matching sizes and timing lining up with the gaps. No OOM forcing or fake pointer flags. Minimal actual graph versus scalar copy reference validates every output; observers/readbacks remain outside the measured range. Use the same already-built backend, no HIP rebuild. An optional small score→CONT→TOP_K subgraph can validate copy/read-only scope in the same capture.

If the copies are confirmed, first proposal is a single admitted packed buffer with disjoint member views and four direct copies (versus nine member-equivalent source payloads in the nested chain), or the existing concat GPU kernel under a narrow validated choice. Direct writers/fused normalization would require a separate arithmetic and owner gate; **no broad packer implementation before the trace**. Preserve the existing F32 normalization, BF16/FP8 edges, per-member routing/journal identity, actual bank peaks and cancellation retirement.
