# Packed per-stream prefill FFN graph primitive

`deepseek4_define_packed_prefill_ffn` in `deepseek4_graph.cpp`, declared in `packed_prefill_ffn_graph.h`, defines one existing adaptive bulk FFN for one to four independent prefill segments. No scheduler, cache, backend kernel, admission policy or execution is changed.

Each segment supplies its **unnormalized collapsed** F32[5120,rows] boundary after attention/HCpreFFN, separate journal, request hash/absolute first position, retained boundary owner, and token-derived hash IDs only for hash-routed layers. Every nonempty segment has6..8192rows; total<=16384. Smaller segments require the caller's existing fallback. A common preferred-version lease is retained in the result. The coordinator authenticates source pointers, version epoch and initialized journal payloads; this graph builder cannot inspect/authenticate device journal headers or the opaque owner.

The adapter uses existing `build_rms_norm`, `build_moe_routing`, `build_shared_ffn`, and extracted unchanged hash-routing weight arithmetic **per segment**, preserving their original matrix dimensions. It concatenates normalized input, selected IDs, routing weights and shared output, then calls `ggml_ds41_bulk_ffn` once. Each result slice feeds its own existing `ggml_ds41_prefill_capture` with the corresponding normalized input, IDs, weights and journal. Graph completion roots include every capture. There is no combined request journal and no cross-request position inference.

The result retains boundary owners/version lease and exposes producer, output views, normalized/IDs/routing tensors and capture completion roots. Output views borrow packed producer storage. Consumers must finish HCpost/capture before reusing its arena, or explicitly copy to admitted independent owners. This builder performs no payload allocation, upload or execution. GGML graph/tensor metadata is allocated in the supplied context as usual. It does not prove serving workspace capacity.

Metadata sizing can build the same graph with descriptor-only inputs, then use the existing gallocr/kernel-scratch planner. Treat input boundaries, journals and canonical weights as borrowed/external; include concat and bulk src5 scratch in the graph estimate. A metadata-only nonexecution owner is not a numerical receipt or runtime version admission.

CPU qualification:

```sh
python3 bench/run_check_packed_prefill_ffn_graph.py --lib-dir /path/to/paired/ggml/libs --output /tmp/check-packed-prefill-ffn
```

The maintained test runs without backend/device initialization, using real GGML concat/bulk/view/capture producers. It checks1..4unequal segments, exactly one bulk op, independent capture source identities and offsets, unchanged single-segment producer inputs, retained owners/version, malformed small/oversized boundaries, mismatched routes/hash IDs, journal aliasing/undersizing and missing owners. All pass with frozen baseline libggml-base. `git diff --check` passes.

The high-level adapter reuses the model graph helpers but has **not** been linked into a rebuilt paired archive or numerically executed during this source/CPU-light task. Prior actual bulk fixture establishes split/packed routed-operator equality, not a replacement for an upcoming integrated branch/journal numerical test. No heavy build or GPU execution was performed for this primitive.

## Two-phase adaptive layer boundary

`adaptive_prefill_layer_boundary.h` adds a one-shot, noncopyable `AdaptivePrefillLayerBoundary` with Empty/Prepared/Finished/Failed states. Caller supplies admitted native collapsed[5120,rows], split[24,rows], and residualHC[20480,rows] tensors. The residual may reuse the existing canonical member transport. CPU pre coefficients stay in existing pinned HC transport; the boundary retains that owner and the common preferred-version lease.

`deepseek4_prepare_adaptive_prefill_layer` uses the existing one-layer implementation through attention, Engram and HCpre-FFN. It snapshots the native boundary before the shared arena can be replanned; actual hash-layer IDs are filled from the existing token lookup. It **advances attention compressor counters and cache.cur_pos once** using the existing epilogue. It performs neither FFN nor tentative FFN journal capture nor HCpost-FFN. Its band output-complete flag remains false. Intermediate attention/HC cache writes can already have occurred: failure/cancellation is not a rollback and must discard the private chunk.

Coordinator calls `boundary.segment()`, defines/executes the packed FFN graph including each stream's capture root, then calls `deepseek4_finish_adaptive_prefill_layer` with that output and matching completion root. Finish fences queued work, executes the existing HCpost graph, publishes canonical residual and marks the band output complete. It does **not** rerun attention/Engram or advance compressor counters again. Layer feature capture and tentative journal/chunk commit remain explicit coordinator steps after successful finish. A supplied completion descriptor is a structural contract, not proof of a successful backend execution: caller must check the packed graph status before finish.

Scope rejects nonadaptive bands, hybrid/cluster/image/verify/logit/CPU-HC paths, KV-only layers, stale band/version/epoch/coefficients, missing canonical initial HC for layer0, missing actual token IDs, unsupported layouts and reused boundaries. Existing `deepseek4_step_layer_range` remains the serial default through a null phase; no caller is switched to the new phase path. Caller must not mutate the member cache/band or its owners between prepare and finish.

Qualification so far: full private `deepseek4_graph.cpp -fsyntax-only` with paired configured compiler flags passes (existing fused-verify unused-variable warning). CPU metadata tests also cover boundary dimensions, noncopyability, prepared-state requirement and PackedSegment mapping. **No integrated two-phase GPU equivalence, replay, journal-commit or allocation qualification has run; production coordinator enablement remains blocked on those tests.**
