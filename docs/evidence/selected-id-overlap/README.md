# Neighbor-query selected compressed-KV overlap

CPU artifact audit only: no runtime hook, GPU execution, or attention implementation.

## Actual evidence and provenance

`short-context.json` records SHA256s of every input, selected-ID payload, analyzer and original driver log. Inputs remain at `/home/llm-server/llm-lab/records/ds41-prefill350/decoder-tail-wide-diagnostic/layer-major/state-layer20-selection.bin` through `state-layer24-selection.bin`. Each file is 2,621,440 bytes: little-endian I32 `[256 queries,2560 carrier entries]`. Only the first512 entries per query are selections; remaining candidate-block carrier entries are excluded. Every selected row has512 distinct nonnegative IDs, range0..4065.

The original driver records actual prompt4066 tokens, cached0, requested4096, prompt file `benchmarks/prompts/ds41/harness-review-4k.txt`, historical engine revision `d109dca6d6961696cf3bae54ee44e68a964f2455`. The diagnostic retains the final256 prompt rows. This is a real short-context inference capture, not random synthetic routing. It is neither current-server precision qualification nor long-context evidence. Layers20–23 have identical selected payload hashes because they share the carrier; do not count them as four independent observations. Layer24 is a separate selection.

Reproduce with Python standard library only:

```sh
python3 tools/analysis/selected_id_overlap.py \
  --directory /home/llm-server/llm-lab/records/ds41-prefill350/decoder-tail-wide-diagnostic/layer-major \
  --output /tmp/selected-id-overlap.json
cmp /tmp/selected-id-overlap.json docs/evidence/selected-id-overlap/short-context.json
```

## Measured tradeoff

All sliding neighboring-query groups, layer20:

| Queries/group | Mean union | Dense compute amplification | Ideal compressed-row fetch reuse |
|---:|---:|---:|---:|
|2|754.99|1.475×|1.356×|
|4|1057.95|2.066×|1.936×|
|8|1418.14|2.770×|2.888×|
|16|1803.59|3.523×|4.542×|

Adjacent Jaccard averages0.3695; layer24 averages0.3715 and yields similar union factors. Compute amplification is union-size/512: dense query×union QK/PV executes entries masked out for each query. Fetch reuse is group×512/union-size and assumes each unique compressed row is fetched once; it is an ideal data-reuse bound, not measured bandwidth or speedup. **Raw sliding-window entries are excluded from both metrics.** Raw-window union/masking and causal validity need separate accounting. No cross-stream KV sharing is assumed.

Group2 may be the better first discriminator: lower arithmetic padding than group16. Current reported QK~5.9/PV~7.4TF/s versus dense~19TF/s suggests potential headroom, but these are different measured workloads, not a promise that a union adapter reaches dense throughput. Packing, union construction, membership masks, softmax/sinks, precision, and output reduction are additional costs. No group choice is approved yet.

## Long-context evidence gap and next-run closure

No retained64K/128K multiquery final selections were found in the searched run/record artifacts. `.cache/ds41-runs/indexer64k-real-capture/metadata.json` has query shape `[128,32,1,1]`: one query only. Its `rowmap` maps scoring candidates, not512 selected neighborhoods. Existing scorer capture also copies large keys and is unnecessary for this question.

Source seams in `runtime/src/deepseek4/deepseek4_graph.cpp`: final top-k construction around2308, shared carrier consumption3078, `ds4_publish_index_selection`4372, historical wide diagnostic16336. The carrier can contain512 selected rows plus candidate blocks; capture only the first512. Exact current line numbers may move.

On the **next already-planned real run**, capture512 consecutive query rows at64K and128K for each distinct selection source, after its graph completes and before reuse. Use bounded pinned1MiB staging per source/window (512×512×4), bounded count, diagnostic-only D2H/file writes outside throughput measurement. Record request/stream hash, absolute query positions, layer/source identity, compression ratio/frontier, selected shape/strides, candidate policy, model/code/library identities, and payload hashes. Preserve actual selected512 plus the existing raw-window semantics; do not recalculate top-k offline from approximate scores.

Then repeat this analyzer and additionally account raw-window unions, padding distributions/p95, candidate-source changes, and per-layer sharing. Only if actual long-context union factors justify it should a small matched union-GEMM control be implemented. Do not incur another full model startup solely for this provisional hypothesis or reopen the previously closed fused-attention implementation.
