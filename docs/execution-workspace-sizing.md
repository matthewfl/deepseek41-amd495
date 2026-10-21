# Execution workspace sizing

The execution bank should reserve enough memory to run every admitted request shape, while using surplus memory for reproducible graph caches. A smaller cache allowance can keep the complete expert baseline and MTP weights resident, avoiding expert reads during inference. The 12 GiB experiment demonstrates this tradeoff for one configuration; it does not establish a general working minimum.

## Next implementation slice

Separate topology construction from allocation at two existing production boundaries:

- `ds4_build_fused_verify_graph` in `deepseek4_fused_verify.inc`, immediately before graph allocation.
- The layer-major attention, HC, and FFN graph slices in `deepseek4_step_layer_range` in `deepseek4_graph.cpp`.

Both production execution and startup sizing must call the same topology builders. A build context supplies typed weight/cache descriptors, HC geometry, request shape, and output/capture requirements. The result contains the graph and named inputs. Production then allocates, uploads, and executes it; sizing stops before those operations. Keep the first slice limited to the normal single-device paged engine and reject unsupported sizing profiles explicitly.

`ggml_gallocr_reserve_n_size()` already simulates allocation without allocating backend payload. Production uses it for fused verification and prefill graph growth. It reports graph arena requirements, including allocator alignment and chunk layout; it is not a complete execution-memory estimate.

Current builders are not metadata-only: they initialize HC mirrors with tensor reads, allocate pinned metadata, and bind live cache/mirror storage. Those side effects must move outside the shared topology boundary. Do not add a separate approximation of the graph's mathematical operations.

## External storage and allocator behavior

The current gallocr considers a tensor with non-null `data` or an existing `buffer` externally allocated (`ggml-alloc.c`, `ggml_gallocr_is_allocated`). Plain `no_alloc` weight tensors have null data and can therefore be counted as temporary allocations, incorrectly charging the entire checkpoint again.

Sizing needs explicit external-leaf semantics for immutable weights and persistent cache storage. Use a narrowly scoped allocator predicate or a non-executing metadata buffer abstraction with correct view relationships. Do not manufacture apparently valid payload pointers. The sizing path must never upload, dereference, read back, or execute these descriptors. Preserve tensor types, strides, views, and backend allocation-size rules.

## Bound simultaneously live owners

The working bound is the maximum of phase totals, not the sum of every graph shape retained in the cache. Each phase must include its persistent owners and any allocations that overlap a transition.

| Phase | Owners that must coexist |
| --- | --- |
| Cold or continued prefill | Contiguous staging cache, chunk embeddings and HC residuals, Engram reader scratch, publication/journal metadata, capture buffers, and the largest live layer graph set |
| Target verification or q1 decode | Canonical paged cache, feature windows, bounded rollback arena, request sampling/logit scratch, and the whole-model verification graph |
| Draft proposal | Immutable draft weights, projected context windows, admitted host scratch, draft graph and temporary outputs; include target owners retained across this phase |
| Phase transition | Both old and new owners until their actual fences, destruction, and allocator retirement complete |

Paged KV, prefix checkpoint state, immutable draft weights, and transport storage already have separate geometry accounting. Keep those buckets separate and count each once. Per-slot owners scale with slots; serialized shared round owners do not.

Backend operations also allocate scratch outside gallocr. For example, `ggml-cuda/mmq.cu` uses pool allocations for quantized activations, routing IDs, and expert bounds. Retain or derive a checked platform/pool allowance and account host metadata and physical page rounding. A graph-arena estimate alone must not become the bank capacity.

Enumerate the admitted topology classes: source and shared-reader layers, output/capture layers, supported verification widths and active lanes, prefill chunk sizes, and compressor/history-bucket boundaries. Maximum context alone is not proof that every temporary reaches its maximum there. Any reduction of the enumeration needs an explicit monotonicity argument.

## Choose the final bank before baseline admission

Compute fixed persistent buckets and a checked execution working bound first. Reserve the unchanged 8 GiB host margin, immutable model/draft storage, and other admitted session/quality owners. Use remaining safe memory for graph-cache allowance, capped by policy, before deciding whether the baseline needs partial residency.

When the complete baseline fits with the working bound, preserve it and shrink optional graph caching. When it does not fit, retain existing partial-baseline admission, minimum runnable expert coverage, demand loading, and dynamic pressure handling. If mandatory owners cannot fit, fail startup with the measured breakdown. Never spend the host reserve or promise memory twice.

Construct and bind the final immutable-capacity bank once. A provisional bank-resize API is unnecessary for this slice. Unused capacity is an admission promise, not physically allocated RAM. Observed allocator high-water from a few startup shapes cannot safely release that promise for shapes not yet visited. If future provisional allocation is used, fence and retire its owners before final admission, and retain the derived bound for all remaining phases.

Existing bank-aware graph eviction should discard reproducible cached graphs before a cache miss allocates its required graph. It must preserve canonical KV, slots, and feature tails. Current prefill allocation failure explicitly fails a request; it does not automatically reduce the chunk and retry. Therefore cache sizing must cover admitted working shapes rather than rely on an unimplemented smaller-chunk fallback. Do not describe explicit allocation failure as transparent recovery.

## Required qualification

CPU tests should prove:

- External weights/cache are excluded, while temporary tensors and views retain correct allocation lifetimes.
- Sizing and execution use identical topology for each supported class, including capture and output requirements.
- Phase overlap, shared versus per-slot owners, kernel scratch, and backend/page alignment are counted exactly once.
- Compressor boundaries, history buckets, q1 through maximum verification width, and chunk tails are included.
- Arithmetic overflow, unsupported geometry, and insufficient working capacity fail clearly.
- Full-baseline-first planning preserves the host margin and existing safe partial-residency fallback.

Then extend existing small random-model GPU fixtures to compare planned charges with actual simultaneous bank peaks, force graph eviction under a constrained bank, and verify exact continuation and other-slot state after rebuilding. Include a deliberately undersized bank to prove deterministic denial without corrupted canonical state. These bounded tests precede one full-model qualification; neither successful tiny tests nor a single measured high-water establishes a universal bound.
