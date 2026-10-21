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

The verifier has **24 graph-cache slots**. `Extra::reset(true)` preserves each slot's upload owner during ordinary slot rebuild. Bank-pressure eviction instead fences both backends, destroys the victim graph and calls `Extra::reset()` without preservation. Native-free LRU and whole-cache destruction also reset upload ownership. A conservative 24-times-measured-maximum upload inventory is therefore 994,639,872 bytes at 65,536 or 1,095,303,168 bytes at 73,728, before physical page/control allocation rounding. This is preferred cache capacity, **not a mandatory working floor**: existing bank-pressure eviction releases the victim upload owner after fencing. Componentwise retained capacity after mixed shapes can exceed one shape's request; for a bounded geometry the protected rebuilding slot is bounded by the componentwise global maximum, not the sum of old and new capacities. A replacement allocation can transiently overlap its old upload owner; count that extra maximum until replacement retires it.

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

## Compact mandatory and optional contract

For one serialized verifier evaluation, the mandatory named graph owners are one active arena, one metadata reservation and one active upload owner, plus the backend scratch bound and shared HC mirrors already inventoried with prefill. Additional retained graph arenas/metadata/uploads are optional cache capacity: the bank-aware LRU evicts them before a new allocation. At the measured 73,728/q5 endpoint, the active graph/metadata/upload/kernel subtotal is **367,298,944 bytes**. Conservatively allowing one old protected upload during replacement raises that named subtotal to **412,936,576 bytes**. These numbers exclude transient host histories and already separately reserved target rollback/session/canonical KV; they are not final serviceability bounds.

An unbuilt slot cannot retain an orphan upload on existing completed paths: gathered graph-build failure calls `fg->destroy()` and `ex->reset()`; native/bank eviction does the same; full-cache destruction fences and resets every extra. During protected rebuild the execution owner remains synchronous and owns its retained upload. The graph's current round is excluded from LRU; its upload must remain live until the round is fenced. This source contract should have a physical-refund regression, rather than changing already-correct eviction to discard ordinary safe reuse.

The production call constructs local row histories by distinct ratio, then copies them per layer and pads compressed histories. On the current libstdc++ implementation, fresh `reserve(n)`/copy construction supplies capacity n; a growing bulk `resize` uses `max(new_size, 2*old_size)`. Therefore a conservative element-capacity bound is twice the maximum padded per-layer histories plus the unpadded distinct-ratio histories. For q rows, define `P = sum_layers q*(127 + padded_compressed_limit(layer))` and `R = sum_distinct_ratios q*(127 + floor((max_context-1)/ratio))`, with zero compressed terms for ratio 0. History element capacity is bounded by `8*(2*P + R)` bytes, plus their vector/control objects. The existing allocator convention must be checked if the standard library changes; C++ alone does not promise this capacity factor.

For the measured maximum geometry, P is approximately 10.72 million I64 elements, so this conservative history-payload envelope is roughly 176 MB. It overlaps graph execution and must not be silently folded into kernel scratch. Other call-local owners include physical-owner I32 and logical-owner I64 arrays (12 bytes per physical block), lane position/negation arrays, ratio-vector/shape-key control arrays and occasional per-input integer uploads. Retained `Extra::paged`, input-binding descriptors and shape keys scale with layers*q; they require separately checked vector capacities/control allocation overhead. Physical malloc headers/rounding and transient replacement overlap remain explicit final-consumer obligations. No unused graph-cache capacity should be promoted to a mandatory floor to cover those obligations.

## Non-executing producer

`size_paged_verifier_working_set` consumes authenticated `PreparedModelDescriptors` and the actual backend buffer type. It enumerates q1..5 single-sequence verification and q1..2 distinct-sequence decode, with starts on raw-window boundaries, both sides of index-selection/candidate thresholds at the first and last query row, and both final compressor parities. Each case is also defined with independent maximal compressed-history geometry. This is metadata only: map values and accepted-prefix payload pointers are not dereferenced. It sums aligned non-view/non-external temporary tensors instead of extrapolating gallocr endpoint reuse. The identity/selected-index concatenation pair is added explicitly because its simultaneous presence is not maximized by the full-score history topology.

The result separates active owners from optional upload cache. It includes one upload replacement overlap, a conservative history capacity, control payload and allocator rounding, plus a complete kernel query. Unsupported kernels or profiles return `supported=false` and no consumable mandatory total. The current host allocation profile is explicitly qualified to libstdc++ 16/glibc 2.44; a different library must be reviewed instead of silently assuming its vector growth/allocation rules.

The control envelope reserves two 64-byte pointer/control entries per graph node, sixteen per layer/lane and 128 fixed entries, plus the actual physical-owner arrays. These counts conservatively cover input bindings, per-layer/per-lane graph descriptors, shape keys, lane controls and transient helper vectors; large row-history payload is counted separately. One page per potential control allocation is exposed as `malloc_rounding`, not hidden inside the graph arena. This deliberately pessimistic bound is a source-qualified allocation inventory, not a claim that malloc headers normally consume a page. Graph/cache/control topology changes must retain this inventory or update its counts.

The first official-header producer run covers 436 metadata families at a 73,728-token limit. It reports 1,467,420,416 bytes of graph temporaries, 33,554,432 metadata, 45,637,632 active upload plus the same replacement overlap, 175,894,200 history capacity, 1,540,992 control capacity, 97,738,752 conservative allocator rounding and 573,440 backend scratch. Its page-rounded mandatory subtotal is **1,868,001,280 bytes**. The other 23 upload slots (1,049,665,536 bytes) are optional and excluded. The control/allocator terms are the declared source-qualified conservative inventory, not measured runtime overhead. Snapshot/journal, immutable HC mirrors, canonical KV and session scratch remain separately owned.
