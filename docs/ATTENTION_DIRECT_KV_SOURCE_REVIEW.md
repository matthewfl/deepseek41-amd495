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
