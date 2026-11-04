# Rejected private route-fast FFN schedule

Prototype code and build commands below refer to experimental commit `32b47d4`,
with results recorded at `11ffc56`. Those kernel changes are not merged into
the main runtime; only this evidence is retained here.

This prototype only swaps the two CTA grid axes. It changes no dot product,
per-lane reduction, quantization, format/pointer selection, routing, output
layout or scratch extent. Compile-time RouteFast defaults false for compact
IQ2 paired gate/up, compact Q2 down, and native FP4 gate/up/down. Existing
legacy/wide/backend entrypoints retain false. Only the new numerical helper
`launch_batched_wide_route_fast` explicitly selects the alternate schedule.
No environment/config flag enables it in production.

Current compact GU grid is576outputtiles x72routes; adjacent same-expert queries
are6routes x576tiles=3456 CTA linear IDs apart. Alternate grid is72routes x576
tiles, reducing that distance to6 CTAs. The GU output tile owns four output
rows,10,560B canonical packed gate+up weights/expert;24distinct experts require
253,440B per tile. Q2 down's16output-row tile owns12,096B/expert,290,304B for24;
the repeat distance changes1920→6 CTAs. Full route-major Q8 input/hidden are
414,720/186,624B. Thus tile-level working sets are small compared with current
six complete compact GU matrices36,495,360B between same-expert queries.
Hardware scheduling/cache behavior is not guaranteed by grid indexing; benefit
must be measured. Logical weight traversal and decode work remain3perexpert.

For production5120x2304 compact weights: gate3,041,280B,up3,041,280B,
down3,870,720B =9,953,280B/expert. AR4with24distinct experts reads238,878,720B
of unique canonical payload. q12with24experts x3routes has the same unique
payload but716,636,160B of logical packed traversals. These are not measured
DRAM traffic counters. Cache hits and repeated small-scale loads make physical
traffic different. Native FP4 is18,800,640B/expert, including all separate scales.

## Fixture and accepted GPU result

`screen_route_fast_ffn.cu` uses actual24experts x3routes across4streams, independent
inputs, zero routing weights, independently owned compact/mixed/native payloads,
invalid-route checks, and scratch canaries. It asserts every route float is
bitwise equal to both existing wide and production q1 paths, then alternates
baseline/candidate timing,9samples with first2discarded, median7. All GPU assertions passed in the coordinated bounded execution below.

Private HIP compile/link succeeds. No installed project library is rebuilt.

```sh
hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 \
  -Iruntime/deps/llama.cpp/ggml/src -Iruntime/deps/llama.cpp/ggml/include \
  tests/runtime/screen_route_fast_ffn.cu -o ~/.cache/ds41-runs/route-fast-ffn
```

Run only after root confirms the server has released the GPU window:

```sh
flock -w120 ~/.cache/ds41-gpu.lock timeout 90s ~/.cache/ds41-runs/route-fast-ffn --route-fast
```

The current live v5 server was not interrupted or used by this build.


## Rejected for current compact/mixed model

Root explicitly stopped v5 native139283 and confirmed launch70335 terminal and
GPU lock released. One timeout90s comparison exited0; no full model was resident.
No additional schedule variants or sweep were run.

| payload format | baseline ms | route-fast ms | speed ratio |
|---|---:|---:|---:|
| compact IQ2/Q2 |4.461124|4.469804|0.998x|
| mixed, two native experts |4.674560|4.714681|0.991x|
| native FP4 only |9.097520|8.139240|1.118x|

All three cases are bitwise equal to the existing wide pipeline AND independent
production q1 launches. Invalid-route/zero-routing tests and scratch canaries
pass. Canonical payload ownership and all six native pointers are unchanged.

The simple cache-locality hypothesis does not produce a gain in the dominant
compact/mixed pipeline. Native-only benefits11.8%, but the actual model's mostly
compact mixture does not. Do not enable this candidate in production. These
results do not identify a hard DRAM bandwidth or arithmetic ceiling: logical
weight volume and grid order alone cannot establish physical cache traffic.
Actual v5 kernel/profile evidence remains necessary before further tuning.
