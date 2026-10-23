# Existing fused router screen (2026-10-23)

The existing `LUCE_DS4_FUSE_ROUTER=1` selects `ggml_ds4_router_select` plus `ggml_ds4_router_weights` in `build_moe_routing`, and the HIP backend fuses those adjacent operations into one kernel. It is default off, supports up to64tokens/1024experts/32selected experts, requires contiguous F32 logits and F32 layer bias, and falls back for per-token selection overrides. No new kernel or production default changed here.

A one-TU model-free actual GGML screen passed40cases: q1..5, random biased logits, exact equal ties, extremes across the softplus threshold/underflow, protected-native selection, each routing-only and with F32gate GEMM5120→384. Selected top6 IDs and all route-weight F32 bits were identical to the unfused graph. These tests exercise the maintained native backend's actual single-launch fusion and unfused separate operators, rather than a reimplementation of its arithmetic. Native source probability expressions, bitonic tie ordering and protected-route policy match; weights explicitly reproduce the32lane XOR reduction, clamp, divide and scaling order.

Raw results: `/home/llm-server/.cache/ds41-runs/router17/results.csv`; stderr confirms gfx1151. Build/run exit0. Timings below are means of40synchronous full `ggml_backend_graph_compute` calls after3warmups, measured by monotonic host clock. They include dispatch and synchronization, and are not isolated GPU event timings.

| q3 case | Unfused µs | Fused µs |
|---|---:|---:|
| Random routing |32.691|15.778|
| Protected routing |50.668|22.943|
| Random gate GEMM+routing |58.838|38.918|
| Protected gate GEMM+routing |72.073|43.120|

This supports a small exact existing opt-in, with approximately0.7–1.2ms/round if40layers saved similarly. It does not support the initially hypothesized5ms saving, an end-to-end speedup claim, or the17TPS goal. Actual graph/cache behavior may change the saving; replay already amortizes much host dispatch overhead.

Reproducer using a stable existing native library build (shared GPU/build flock held by helper):

```sh
python tools/check_router_fusion.py \
  --library-root /home/llm-server/ds41-adaptive-runtime/build/server/runtime/deps/llama.cpp/ggml/src \
  --output /home/llm-server/.cache/ds41-runs/router17-repeat
```

No full model, expert payload or serving process is loaded. The fixture asserts IDs exact and weight maxabs≤2e-7; the executed40cases were all bitexact with maxabs0. Production flag must be installed after environment sanitization and recorded in qualification provenance if evaluated.
