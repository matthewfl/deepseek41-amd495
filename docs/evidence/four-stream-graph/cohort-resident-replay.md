# Typed cohort resident-scope width regression

`Ds4FusedResidentScope::acquire` retained an unconditional five-row limit after typed cohort graphs were introduced. This prevented q8/q12 from even attempting a resident lease, so those invocations could never enter eager replay.

`DeepSeek4FusedDecodeGraph::typed_paged_cohort_rows` records builder identity after the existing typed manifest/snapshot/journal validation. It is cleared by `reset_nodes`, retained with the cached graph, and owns no transaction/lease. Ordinary graphs retain their <=5 limit. Wider resident eligibility requires marker==actual rows, actual rows<=12, and actual rows<=startup `admitted_cohort_rows`<=12. The actual resident acquisition and all cancellation/pressure/ownership/backend/scheduler guards remain unchanged. Existing cache keys already distinguish typed cohort manifests.

Reproduce with the maintained random-weight target fixture:

```
flock ~/.cache/ds41-gpu.lock env DS41_COHORT_GRAPH_TEST=1 DS41_COHORT_REPLAY_TEST=1 ./build/server/ds41-gpu-paged-mtp-target
```

Source/archive pairing in the recorded run is root050185a headers and the root3a0aeb1 archive, plus this private graph TU. No loaded libraries were rebuilt.

Evidence has two deliberately separate parts:

* CPU eligibility checks cover ordinary1..5, rejection of ordinary6..13 even with admission12, typed8/12 admission, insufficient/zero admission, mismatched marker, >12, and reset. The actual typed cohort builder's metadata graphs also assert their markers for q8/q12/mixedq9. Existing numerical/state/snapshot/journal and random-head argmax checks passed.
* Fully owned actual tagged FFN GGML graphs at5120 input,2304 intermediate,6 routes, q8 and q12 copy canonical IQ2_XXS gate/up and Q2_K down payloads into independent owned buffers. The proof retains every weight/input/output/context/provider owner; no dummy resident lease is supplied. Each graph uses a real admitted workspace provider and eager pool budget. Compared with eager execution, all output values and every ALLN journal image are bitwise identical across six authorized backend runs. Each reports captures1/replays4/fallbacks0; the aggregate reports captures2/replays8/fallbacks0 and HIP node maximum13. Captured executables are invalidated before owner destruction.

This is a CPU gate plus actual backend operator replay qualification. The tiny registry deliberately lacks a VMM baseline catalog and cannot furnish a production `ResidentGraphLease`; these results do not claim a captured full cohort model graph. The next serving run must verify actual full-model capture/replay counters.

An initial setup omitted `GGML_CUDA_EAGER_POOL_ARENA=1`, so backend authorization refused the scope. The maintained replay test now sets it before constructing/warming the graph. No fallback is counted as successful replay.
