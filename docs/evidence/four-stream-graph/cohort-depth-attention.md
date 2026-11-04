# Rejected concat-based cohort attention candidate

The candidate is **OFF by default** (`LUCE_DS41_COHORT_DEPTH_ATTENTION=1` is diagnostic only). Do not enable it in serving: its packing-inclusive captured pipeline is slower, and a complete production allocation union has not been proved.

It preserves the slot-major mutation/snapshot/journal loop. Query and indexer selection execute in their original chronological interval. Each deferred row takes an explicit graph-owned raw128 DUP snapshot. Four distinct slots at the same local prefix are combined using the existing independent q4 kernel after all chronological writes. Maps alone are packed depth-major in the existing host upload plane, avoiding dense GPU map concatenation. Context columns scatter back to the original global rows. Eligibility retains the existing kernel geometry/schedule guard, requires ratio1/2 and equal map capacities, and certifies that later same-slot writes retain each compressed prefix. Partial groups remain q1. The diagnostic flag participates in the graph key.

The maintained `ds41-gpu-paged-mtp-target` fixture supports:

```
flock ~/.cache/ds41-gpu.lock env DS41_COHORT_GRAPH_TEST=1 DS41_COHORT_DEPTH_TEST=1 ./build/server/ds41-gpu-paged-mtp-target
flock ~/.cache/ds41-gpu.lock env DS41_COHORT_GRAPH_TEST=1 DS41_COHORT_DEPTH_TEST=1 DS41_COHORT_DEPTH_128K=1 ./build/server/ds41-gpu-paged-mtp-target
```

These load bounded random fixture weights, not model weights. Cases are widths2/2/2/2,3/3/3/3,3/2/1/3; physical slots2/1/0/3; nonuniform positions crossing ratio2 emission boundaries; nonzero deterministic synthetic raw/compressed/index KV; independent fragmented pages. Actual q4 flash-node counts across two layers are4/6/2. Preprojection layer0 contexts are checked at NMSE<=1e-8 and were byte-identical in the recorded run. All q12 logits/features/cache/snapshot payloads were exact against per-slot width3 references. At128K, q8 and mixed q9 retain the pre-existing serial-width arithmetic differences: logits NMSE2.77e-6/6.28e-6, feature NMSE2.75e-7/8.81e-7; random nonzero-head argmax is unchanged for every row. Engram snapshot headers and journal merge validation remain exact. This does not compare q8 against a separate same-width candidate-OFF run.

The timing diagnostic takes all six actual q4 flash operands of the q12 graph (two layers), freezes their values with aliases while the original owners remain alive, and constructs serial q1 or grouped graphs. It includes raw assembly in both cases, the candidate's additional raw DUP, query/raw/mask/selection concatenations, indexed-row preprocessing, flash, and split reduction. It excludes projections, direct indexer scoring, common raw-history gathers/mask casts, snapshots/journals, and context scatter. After warmup it explicitly captures each graph with HIP, measures16 captured launches, destroys the executable, and only then frees owners. It is a local lifetime-bounded capture, not a claim of production resident-lease integration. An earlier environment-only replay attempt reported `missing_resident_lease`, captures0, and is not used as replay evidence.

Recorded gfx1151 at128K:

| Two-layer q12 pipeline | Milliseconds |
| --- | ---: |
| Serial q1 | 1.107648 |
| Grouped q4 including packing | 1.631050 |
| Serial/grouped | 0.679x |

The straightforward packing approach is rejected. Existing private q4 kernel gains cannot be applied to the complete cohort graph without charging these copies and launches. No synthetic TPS is inferred.

Small two-layer metadata comparison at128K (not the production3108-topology envelope): q8 native arena22,542,464→23,883,904B; q12 arena33,764,608B in both variants; q9 arena25,317,504B in both variants. q8/q12 kernel pool increases3,751,936B. All reported kernel coverage flags are complete for these metadata graphs. This is not proof that the prior production admission covers the new candidate; the union requires independent full-envelope qualification before any enablement.

A potentially worthwhile next structure is shared output banks with regular strided depth views. The kernel already has per-query raw/map strides. Current post-RoPE query, selected-index, and F16 mask tensors are produced separately per row, however, so they cannot all become zero-copy views merely by viewing the existing batched pre-RoPE projections. That requires a scoped output-ownership/build-placement change rather than tuning concat widths.
