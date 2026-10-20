# Direct-global KV fragment feasibility, source review only

This is support for the attention owner's bounded experiment, not an implemented
optimization or performance claim. AITER's first measured fallback was much slower,
so AOT integration is deferred; no Python process or exported kernel is added.

Current `ds4_flash_attn_d512_streaming_wmma_kernel<2,true,true,16>` in
`server/deps/llama.cpp/ggml/src/ggml-cuda/fattn.cu` copies16×512 half values to
`staged_rows_major`, then uses the same rows for QK and PV. The actual trace
records33,792B LDS,168VGPR,128SGPR, zero scratch and512threads per workgroup.
Removing the16KiB row stage leaves roughly17.4KiB LDS, but two resident CTAs are
**not guaranteed**: register limits also apply. Query `hipOccupancyMaxActiveBlocksPerMultiprocessor`
for the actual compiled function before attributing a win to occupancy.

On gfx1151's RDNA3 path, mma.cuh selects `DATA_LAYOUT_I_MAJOR_MIRRORED`.
`tile<16,8,half2>` has8elements/thread, `get_i(e)=lane%16`, `get_j(e)=e`.
Lanes16..31 mirror lanes0..15. The existing QK `load_generic` therefore means:

```text
key = input_tile::get_i(e)
pair = input_tile::get_j(e)
key_tile.x[e] = half2(kv[selected_row_ids[key]][dim_base + 2*pair : +2])
```

A direct global load can fill the same fragment registers without a transpose.
Each row must be validated before forming/dereferencing its pointer, and invalid
rows must produce exact half zeros. The32-byte per-thread row slice can preserve
16-byte alignment: row stride1024B, dim_base is a multiple of16half values.
PV currently constructs its other input with:

```text
dim = dim_base + input_tile::get_i(e)
pair = input_tile::get_j(e)
value_tile.x[e] = half2(
    kv[selected_row_ids[2*pair]][dim],
    kv[selected_row_ids[2*pair + 1]][dim])
```

This mapping can also read global memory directly, separately guarding both row
IDs. No Q conversion, score scale, mask, softmax sum, sink, inverse-RoPE or output
arithmetic needs to change; exact output is expected if the same WMMA/reduction
order is preserved. A small complete-output test must still confirm it.

The two barriers before QK have different purposes. If `selected_row_ids` stays
shared, the first barrier is required to publish cross-wave IDs. Only the second,
after the row staging loop, can disappear. To remove both, derive the selected
row locally from row_base+key using raw visibility bounds and token_rows for QK
and PV. The initial tid<16 selected_mask writes are then consumed only after the
existing post-QK partial_scores barrier, which supplies their required ordering.
The final barrier after the last head group must remain to protect next-stage
mask/partial state reuse. Do not delete all surrounding barriers mechanically.

Traffic is the tradeoff. The stage currently loads16KiB global KV once, then
reuses LDS across2headgroups and QK/PV. Direct reads repeat that tile logically
four times, in addition to mirrored fragment operands. QK reads scattered selected
rows but contiguous16dimensions per lane; PV reads contiguous16dimensions across
a half-wave, with the partner half-wave duplicating it. Cache transactions can
serve those repeated reads, but16KiB per CTA competes for cache when occupancy
increases. The bounded measurement must check actual resources and timing; source
inspection does not establish that this will outperform staging.

## Follow-on: share barriers across independent head groups

With separate `partial_scores[HEAD_GROUPS][NWAVES][16][16]` and
`softmax_weights[HEAD_GROUPS][16][16]`, the stage can compute QK for every head
group before one barrier, reduce all groups before a second, evaluate all head
softmax states before a third, and compute all PV products before a fourth.
Keep one local score_acc inside the QK head-group loop rather than retaining
an array of group accumulators. Existing query/output fragment arrays already
retain independent group state. This is source-only feasibility, not a timing
result or instruction-count guarantee.

For group g, the partial offset is
`g*NWAVES*256 + (wave*16 + key)*16 + head`; the reduced result overwrites
`g*NWAVES*256 + key*16 + head`. In-place reduction is race-free because each
job owns a distinct(group,key,head) and reads only that job's source-wave slots.
The source-wave reduction remains ascending, and each head's online softmax
keeps the original ascending key order and rounding. QK slice order and PV
accumulation order must also remain unchanged. Reordering independent groups
across phases does not change those per-head operations.

There are `HEAD_GROUPS*256` reduction jobs. HG2/NWAVES16 has exactly512threads,
but the existing NWAVES8 specialization has256threads, and HG4 needs1024jobs.
Use `for(job=tid;job<HEAD_GROUPS*256;job+=N_THREADS)` or explicitly restrict the
specialization; a single `if(tid<HEAD_GROUPS*256)` would silently omit work.
Softmax jobs are `HEAD_GROUPS*16`, using group=state/16 and head=state%16.

The final stage barrier is required: a faster group/thread must not overwrite
next-stage partial scores, selected masks or old_scale while another wave is
still using previous-stage softmax/output rescaling. The first post-QK barrier
publishes selected masks before reductions use them. Shared selected row IDs
would still need a preceding barrier; locally deriving IDs permits the four
barriers above, otherwise there are five. Preserve the existing final sink
update barrier after the last stage.

Resource accounting differs from the first direct-KV proposal. At HG2/NWAVES16,
removing16,384B row stage but adding16,384B partial scratch and512B softmax yields
**34,304B LDS**, versus33,792B originally. This still exceeds32KiB; it targets
fewer barriers rather than two resident CTAs. HG4/NWAVES16 would need68,480B,
above64KiB, requiring a fallback or a different scratch design. HG2/NWAVES8
would use17,920B, but its larger per-thread query/output fragments may constrain
register occupancy. Validate actual compiled resources rather than assuming a
new occupancy level from source arrays alone.

## Actual wave-owned resource audit

The new four-wave prototype's accum_tile has8F32 elements on AMD WMMA, so eight
persistent PV tiles require64VGPR, not128. Both compiled prototypes already used
eight lanes per softmax head; a serial64-score softmax was **not** the cause of
their measured register count. The query-LDS/PV-outer-loop follow-on still had
192VGPR and200B/thread scratch and was over twice as slow as the established
kernel, so further work requires specific compiler evidence.

Actual disassembly of its maskless indexed symbol (a1d1fd6c07ad90da object)
provides that evidence: all128 `global_load_u16` operations for eight PV slices
occur in the0xEDDC4..0xF2EAC loading region, then branch back to a cluster of
eight WMMAs at0xEDC54..0xEDDB8. Packed live inputs reachv191, and scratch reloads
of accumulator blocks are interleaved with that WMMA cluster. This confirms
hoisted live PV operands, not a mistaken fragment-element count. One scheduling
barrier test after each static PV MMA is justified by that evidence; no further
performance claim is made here. LLVM declares sched_barrier(0) to block instruction
motion during scheduling but IntrNoMem, so it need not undo prior IR-level
hoisting/CSE. Dynamic-indexing output_acc to disable unrolling can itself spill
the register array and is not an automatic fix.
