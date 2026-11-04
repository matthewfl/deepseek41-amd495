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
