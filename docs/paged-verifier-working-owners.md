# Paged verifier working owners

This inventory supports execution-bank planning; it is not a complete bank minimum. It sizes the prepared official DS4.1 target header without reading weights, Engram rows or KV payload. The shared production verifier builder defines the graph, and the HIP buffer type supplies allocator sizing. No inference runs.

The qualification uses two cache slots, full physical page capacity, context limits 65,536 and 73,728, normal F32 raw/F16 compressed KV, adaptive FFN bindings and `bucket_history=false`. MTP captures layers 36, 37 and 38 and verifies one contiguous sequence with q=1..5. Ordinary decode captures no features and uses one or two distinct sequences. The last row ends at the context limit. Compressed-history padding matches the execution entrypoint. These are endpoint measurements, not proof that every shorter position or emission combination has a smaller arena.

## Measured owners

All sizes below are bytes. Each graph also reserves **33,554,432 bytes of tensor metadata**. The complete backend kernel-pool bound is **573,440 bytes** for every measured shape; it is separate from the graph arena.

| Context | MTP rows | Graph arena | Per-slot upload payload |
|---:|---:|---:|---:|
| 65,536 | 1 | 56,834,176 | 10,821,632 |
| 65,536 | 2 | 117,070,208 | 18,214,912 |
| 65,536 | 3 | 172,136,064 | 25,608,192 |
| 65,536 | 4 | 227,201,920 | 34,050,048 |
| 65,536 | 5 | 282,782,080 | 41,443,328 |
| 73,728 | 1 | 57,784,448 | 11,870,208 |
| 73,728 | 2 | 118,970,752 | 20,312,064 |
| 73,728 | 3 | 174,986,880 | 28,753,920 |
| 73,728 | 4 | 231,003,008 | 37,195,776 |
| 73,728 | 5 | 287,533,440 | 45,637,632 |

Ordinary two-sequence q2 uses arena 117,082,496 bytes at 65,536 and 118,983,040 bytes at 73,728; its upload payload matches the corresponding MTP q2 row. Ordinary q1 has the same arena/upload as MTP q1.

`NumericUploadLayout` owns Engram keys and reader scratch, I32 controls (`5 * layers * q`), I64 controls (`8 * layers * q`) and logical-to-physical gather IDs. Gather capacity rounds up to 262,144 elements. The normal unbucketed profile allocates no context mask in this owner and does not allocate the legacy pageable bundle vectors.

The verifier has **24 graph-cache slots**. `Extra::reset(true)` preserves each slot's upload owner, even when its graph arena is evicted. A conservative 24-times-measured-maximum upload inventory is therefore 994,639,872 bytes at 65,536 or 1,095,303,168 bytes at 73,728, before physical page/control allocation rounding. This inventory must not be replaced by one upload maximum unless fenced cache retirement actually releases the other owners. Componentwise retained capacity after mixed shapes can exceed a particular shape's request; the final policy must bound that growth explicitly.

## Owners counted elsewhere

The shared target rollback allocation already contains accepted-prefix state images. One serialized prefix state is 5,267,968 bytes; q2..5 add respectively one through four images, up to 21,071,872 bytes. Learning journal images occupy 7,575,040 bytes (40 layers, four prefixes). These are views into the existing admitted target scratch, not additional verifier payload allocations. Sizing passes their exact stride/count descriptors with null host/device payload pointers.

Canonical KV, immutable model tensors, request feature windows, projected draft context and target rollback are separate owners. Immutable HC host/device mirrors are shared with prefill and must be counted once. The MTP draft/projection/head aggregate is also separate from target-verifier graphs.

## Remaining accounting and qualification

Per-call `prepared` and `rows_by_ratio` history vectors, graph shape keys, retained per-layer bindings and other C++ control vectors are outside the gallocr arena. Prepared history alone has I64 row payload proportional to the gather map (about 85.7 MB for the measured 73,728/q5 shape), plus the distinct-ratio copies. A final admission bound needs checked vector capacity accounting or bounded owned storage, including allocator overhead; logical element counts alone do not prove physical capacity.

Required regression contracts are:

- Compare sizing topology and actual allocator sizes under the same backend facts, capture layers, compression phases and q1..5 geometry.
- Include the actual 65,537- and 73,729-column TOP_K inputs caused by padded history/current rows. The backend query must return complete, and execution scratch must remain within its queried charge. The registered long-history TOP_K fixture covers exact selections and physical bounds for rows 1 and 5.
- Exercise accepted-prefix state/journal writes using null payload descriptors in metadata mode; no fake addresses or payload reads.
- Account every retained upload slot, including growth across rebuilds; retirement must fence before releasing upload/read scratch.
- Keep a complete kernel estimate mandatory. An unsupported node returns diagnostics, never a usable zero estimate.

The header-only run used source ABI `87e2f6f` and the long-history TOP_K query correction `16b3a63`. All 14 shape queries completed with supported kernel bounds. Machine-local evidence is in `~/.cache/ds41-runs/verifier-owner-inventory/official-topk-fixed.log`; it is evidence for this inventory, not a general serviceability proof.
