# Exact direct paged indexer B loads

`LUCE_DS41_INDEXER_DIRECT_PAGED_B=1` opts certified canonical page maps into direct F16 WMMA B loads. Default remains off. No additional packed cache, arithmetic changes, quantization, approximation, candidate restriction, or persistent allocation is introduced. The same F32 query-to-F16 rounding, K16 MMA order, head order, weights, visibility mask and score stores are retained. Removing the 32KiB LDS key tile and its staging barrier increases occupancy and removes redundant staging. Generic row maps retain the existing kernel.

Admission is explicit: only the canonical metadata constructor sets `indexer_page_rows`, only chronological visible-prefix maps reach the scorer, and legacy padded-history holes are excluded. The graph cache key includes the flag; synthetic admission metadata clears certification. Ratios 1/2/4 have 128/64/32 rows per physical page. Every logical group of 16 starts at physical row divisible by 16, lies within its allocated page, and each column advances by exactly one row. Therefore each complete 16x128 F16 tile, including invisible future columns of a partial prefix, stays within the allocated page. Loads cover dimensions 0..127 with no overread. Padded hidden map entries can repeat zero and are never relied upon for visible contiguity. The existing output mask hides future columns; WMMA columns remain independent.

Maintained model-free reproducer (caller holds GPU lock):

```
flock /home/llm-server/.cache/ds41-gpu.lock python3 tools/check_indexer_direct_paged.py --reference-build /home/llm-server/ds41-adaptive-runtime/build/server --output build/indexer-direct
```

The fixture compiles the actual modified scorer TU without modifying the reference build. Geometry matches production: 32 heads, dimension128, canonical F16 keys, F32 queries/weights, 64K logical context, ratios1/2/4, q1..5. All30 cases compare every score bit, CPU stable top512 indices, and finite masked outputs. Partial pages poison every future key column with NaN. Actual host dispatch counter confirms certified selection and arbitrary reversed-map generic fallback. This does not claim an end-to-end token-quality qualification or GPU top-k implementation test.

On gfx1151, all30 cases pass. Ratio1 q1 staged0.37ms→direct0.047ms; q3 approximately1.07ms→0.13ms. Across cases direct scoring is approximately7–8x faster. Full raw measurements are in `docs/evidence/indexer-direct-paged-gfx1151.txt`. Whole-model benefit requires separate measurement: score accounts for only part of total decode time.

CPU constructor contract regression: compile `check_paged_map_buckets.cpp` with `deepseek4_paged_cache.cpp`, `-O2 -ffunction-sections -fdata-sections -Wl,--gc-sections`, and runtime/include, runtime/src, ggml/include include paths. It passes ratios1/2/4, fragmented pages, bucket boundaries, q1..5, and continuation, explicitly checking every visible16-row physical tile and bounds.
