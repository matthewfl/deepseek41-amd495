# Separate topology metadata from captured HIP nodes

The q8/q12 typed resident-width fix exposed another independent hard cutoff: eager replay rejected any ggml graph above8192 nodes. Actual authenticated40-layer metadata gives12676 nodes for uniform q8 and19119/19491 for uniform q12, before feature-capture copies. Views and other metadata operations count toward ggml topology without necessarily launching HIP nodes.

The bounded topology allowance is now32768 ggml nodes. Captured executable acceptance remains bounded by32768 HIP nodes **across all live entries**; a single executable consumes that same shared budget. The existing256MiB opaque driver reservation,8MiB aggregate signature capacity, six-entry cache, and provider accounting are unchanged. If existing entries consume too much aggregate HIP-node budget, the existing `captured_node_limit` eager fallback remains; this change does not add node-budget LRU eviction. Check that fallback and capture/replay counts in the next full-model run.

The complete cohort startup envelope now checks the shared topology bound for every one of its3108 replay-qualified families before granting cohort row admission. The separate ordinary AR full401408-capacity path is untouched. This is a topology prerequisite, not proof of every actual HIP capture or operation's capture safety.

`ds41-bench-cohort-graph-nodes` is an optional metadata-only benchmark target. It authenticates prepared model descriptors against the checkpoint catalog, constructs native-shape cohort graphs without weight payloads/backend initialization/GPU allocation, and checks uniform widths2/3 at both compressor parities near the admitted band ceiling. It intentionally reports CPU arena sizes and does not claim captured HIP node counts or a qualified HIP pool receipt. With the v4 production GGML_/LUCE_ flags recorded alongside the output:

| Rows | ggml nodes | Conservative signature bytes |
| --- | ---: | ---: |
| q8 parity0/1 | 12676 | see raw metadata output |
| q12 parity0 | 19119 | see raw metadata output |
| q12 parity1 | 19491 | see raw metadata output |

The signature bound follows the backend's field visitation/first-visit rules. Every pointer costs the maximum10 varint bytes, each reversible64-byte name/parameter block costs its maximum66 bytes, and actual scalar extents/strides/environment lengths are counted. Thus it does not assume CPU null pointers have the same size as device pointers. All measured bounds are below the unchanged8,388,608-byte cap. These are individual signatures; aggregate capacity may still cause bounded LRU eviction.

Reproduction:

```
# Configure optional GPU benchmark targets, but this executable performs no GPU work.
cmake --build build/server --target ds41-bench-cohort-graph-nodes
# Export the recorded production flags first.
build/server/ds41-bench-cohort-graph-nodes prepared-target.gguf checkpoint.sqlite
```

The maintained owned FFN replay fixture additionally supports:

```
flock ~/.cache/ds41-gpu.lock env DS41_COHORT_GRAPH_TEST=1 DS41_COHORT_REPLAY_TEST=1 DS41_COHORT_REPLAY_TOPOLOGY_TEST=1 build/server/ds41-gpu-paged-mtp-target
```

This actual backend test owns canonical IQ2/Q2 payloads, scratch/provider, all input/output/journal buffers, and topology metadata. Metadata-view chains feed a meaningful5120/2304/6-route tagged FFN. Graphs with9001,19491,and32768 nodes each produce one capture/four replays/zero fallbacks, with bitwise exact output and every ALLN journal image versus eager. A32769-node graph produces zero captures/replays and one `unsupported_graph_or_arena` fallback. Its final journal counter is exactly12 and its images equal one eager execution, proving that rejecting capture does not execute writable journals twice. Signature peak at the exact topology boundary is4,030,804 bytes; captured HIP peak is13. Pure limit checks also exercise32768/32769 topology acceptance and remaining aggregate HIP budget arithmetic.

The isolated regression linked one privately compiled backend TU with existing read-only backend objects and a copied3409c93 common archive. Main build artifacts were not mutated. GPU duration was under one second; no model payload load or startup sweep ran. Full-model capture/replay counters remain the final integration check.
