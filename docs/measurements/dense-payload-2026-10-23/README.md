# Dense projection payload audit: actual 40-layer checkpoint

CPU-only audit of the prepared native-row264 target and native MTP checkpoint.
The small `metadata-reader.cpp` calls `gguf_init_from_file(no_alloc=true,
ctx=&headers)` and enumerates GGML tensor shapes/types/byte counts. It does not
read model tensor payloads or initialize a GPU. Exact selected tensor records
and arithmetic are in `payload.json`. The target has 40 layers and the drafter
three; multiplying component savings by 61 would be incorrect for this model.

## Logical weight payload per ordinary verifier round

Decimal GB below count a matrix once when its existing narrow kernel reuses
weights across all query columns. They are logical single-pass payloads, not
DRAM hardware-counter readings. Ratios assume all these weights must be served
from memory each round; cross-round cache hits would weaken that assumption.
Activation/output traffic, norms, small gathered rows, launches and FMA work are
omitted, so these are optimistic service-time calculations.

| Component | GB per round | Source behavior |
| --- | ---: | --- |
| Target query B, 40 × 1280→32768 | 1.730150400 | Native MXFP8, q2–q5 each batched once after the eight-column patch |
| Target output B, 40 × 8192→5120 | 1.730150400 | Same |
| Target grouped output A, 40 × 8×(4096→1024) | 1.384120320 | Same; grouping does not duplicate weight rows |
| Target query A, 40 × 5120→1280 | 0.270336000 | Same |
| Target raw KV, 40 × 5120→512 | 0.108134400 | Every paged lane writes its layer's raw KV |
| Target shared gate/up/down, 40 × three matrices | 1.459814400 | Direct `build_shared_ffn` batched matmuls, no 4+1 helper split |
| Two target Engram KV projections | 0.324403200 | Batched native MXFP8 |
| **Target native subtotal** | **7.007109120** | Exact encoded blocks include their scale bytes |
| Target HC F32 + BF16 routers | 0.314572800 | Optimistic once per matrix; HC q5 still uses 4+1, adding at most 0.157286400 GB |
| Target sequential indexer-query/proj and compressor gate/KV | 0.082575360 × q | Chronological lane cores currently run these separately |
| Drafter dense body, including main projection, HC and router | 0.598032384 | Full drafter block is computed regardless of selected verifier width |
| Tied BF16 drafter LM head | 1.323827200 | q−1 candidate columns batched together; it does not split 4+1 |
| Sequential BF16 Markov W2 bias | 0.066191360 × (q−1) | Each candidate depends on previous argmax; W1 only gathers one 256-value row |

The ordinary target binary-vocabulary operator is outside the trace's
`ggml.MUL_MAT` bucket. Its packed scan/rerank traffic therefore is not added to
this comparison. A full-logit target head instead adds a BF16 scan; q5 full
logits can additionally split 4+1 and reread that head, but that is not the
ordinary binary-greedy verifier used by this trace. Final pending-token handoff
and cold startup are request boundaries rather than every-round terms.

| Width | Major single-pass payload GB | Service ms at nominal 256 GB/s | Service ms at measured 226 GB/s |
| --- | ---: | ---: | ---: |
| q2 | 9.474884 | 37.011 | 41.924 |
| q3 | 9.623650 | 37.592 | 42.583 |
| q4 | 9.772417 | 38.174 | 43.241 |
| q5 | 9.921184 | 38.755 | 43.899 |

The table uses the optimistic once-per-matrix HC term, including at q5, and
omits the tiny emitted-row index-key matmuls. The q5 HC reread adds only
0.61 ms at nominal bandwidth or 0.70 ms at 226 GB/s. The large MXFP8 4+1
rereads have already been removed by the separate projection patch.

## Comparison with measured q3 trace

The baseline trace's marker-delimited cold decode contains 60 rounds.
`analysis.json` reports 3208.40098 ms of `ggml.MUL_MAT`, or **53.47335 ms/round**.
`quick-kernels.json` attributes 2198.001713 ms to `mul_mat_vec_mxfp8<3,4>`, or
**36.63336 ms/round**. The 7.007 GB target-native subtotal alone requires about
31.005 ms at 226 GB/s, leaving only about 5.63 ms within that dominant kernel
family under this service-time assumption. This comparison is a bounded
screen, not a fresh attribution of every runtime matrix or a counter-based
bandwidth measurement.

For all major dense work, nominal 256 GB/s leaves about 15.88 ms versus the
53.47-ms trace bucket; at 226 GB/s it leaves about 10.89 ms, before activation
traffic, launch costs and arithmetic. Consequently this audit does **not**
identify a credible additional 20-ms dense-kernel saving after the q5 split fix.
A nearby launch geometry or BLAS choice cannot remove the matrix payload.

The remaining sequential indexer/compressor scans total only about 0.25 GB at
q3 (~1.10 ms at 226 GB/s), so perfect batching there cannot provide 20 ms.
Caching Markov bias exactly by previous token can avoid at most the much
smaller 66-MB scans, not the 1.324-GB tied LM head. HC's 20480→24 thin matrices
have low row occupancy: the trace's F32 three-column family totals about
1.68 ms/round versus ~0.70 ms for the target HC weight bytes at 226 GB/s.
That identifies a small instruction/occupancy opportunity, not a 20-ms one.

Source boundaries checked: `ds4_projection_part_columns`,
`build_mla_qkv_projection`, `build_mla_output_projection`, `build_shared_ffn`,
`build_moe_routing`, the per-lane compressor/indexer calls in
`deepseek4_fused_verify.inc`, `dspark_build_draft_graph`, and
`build_markov_chain_graph`. The trace artifacts remain under
`~/.cache/ds41-runs/decode17-baseline-profile/`. No GPU work or substantial CPU
build was performed during the concurrent full-model grid.
