# Exact page-range construction for compressed history

The gathered verifier prepares chronological compressed-row addresses on every
invocation. The old loop recomputed the compression/page geometry for every
history row, including several runtime integer divisions. At 64K, ratio-one
and ratio-two histories dominate this CPU work.

The constructor now validates every active physical page exactly as before,
then fills each page's contiguous compressed-row range. All supported ratios
(1, 2, 4 and 128) divide the 128-token page. A partial final page contributes
only its completed groups. The current-row scatter still uses the existing
checked helper. There is no cross-round cache: COW, rollback, slot changes and
fragmented page tables are read and validated anew. Output is published only
after the whole constructor succeeds, preserving failure behavior.

The frozen previous per-group constructor in `bench/paged_map_blockwalk.cpp`
provides a separate address-generation oracle. All output fields match across
3,000 randomized valid/invalid cases, including inactive lanes with invalid
positions, malformed physical IDs and out-of-range frontiers. The maintained
shared-map and bucket fixtures also pass.
The native server was rebuilt with 32 threads. Its maintained synthetic 64K
target fixture passes in 1.34 seconds, exercising the constructor through the
GPU execution path without loading the full model.

The same standalone CPU process alternates old/new constructors for 31 paired
samples, 30 invocations per sample, with fresh output allocations. At 64K, the
saved evidence measures ratio-one plus ratio-two preparation at **0.828→0.033
ms for q2** and **1.252→0.176 ms for q3**. A prior screen measured q2 0.751→0.029
ms; variation is disclosed rather than selecting one result. Ratio-zero changes
by less than 0.3 microseconds. These are CPU component measurements, not serving
TPS or a guaranteed end-to-end improvement. The latest system diagnostic's
map-preparation timer averaged about 1.34 ms, but that diagnostic forced eager
GPU execution and cannot establish normal replay throughput.

Reproduce from the repository root:

```sh
g++ -O3 -std=c++20 -UNDEBUG -DLUCE_DS4_PLAN_ONLY -Iruntime/src \
  bench/paged_map_blockwalk.cpp runtime/src/deepseek4/deepseek4_paged_cache.cpp \
  -o /tmp/ds41-map-block-bench
flock ~/.cache/ds41-gpu.lock /tmp/ds41-map-block-bench
```

Raw results are in `docs/evidence/paged-map-blockwalk/cpu-screen.txt`. No model,
GPU workload, precision, admission limit or expert-residency policy changes.
