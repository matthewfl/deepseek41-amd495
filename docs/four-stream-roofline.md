# Can four 128K streams reach 40 aggregate decode TPS?

Analysis dated 2026-11-04. Configuration stays at 401,408 tokens per stream,
four slots, balanced power policy, and unchanged target quantization. This is
an analytical estimate using current source, prepared tensor metadata and
existing measurements. No new full-model benchmark was run for this analysis.
The numerical inputs and sensitivity cases are in
evidence/estimate.json (archived: `docs/evidence/four-stream-roofline/estimate.json`).

## Assessment

**Independent KV work is a real scaling limit, and ordinary dense weight
sharing is already present. Batching alone does not establish a path from the
current measurements to 40 TPS.** The memory payload estimate does not make
40 TPS physically impossible, particularly with speculation. However, the
measured compact FFN, independent attention work and control/draft overhead
make it an aggressive target. The new component gains do not yet demonstrate
that the remaining budget can be met.

The important distinction is between *possible at the hardware bandwidth
ceiling* and *possible with our current kernels*. Reducing payload bytes does
not reduce dot products, quantized decoding instructions, softmax work or
launches in the same proportion. The grouped expert experiment demonstrates
this directly: an ideal threefold reduction in expert payload traversal
produced about a 1.46–1.48× measured pipeline improvement, not 3×.

## Hardware roof and time budget

AMD specifies a 256-bit LPDDR5x-8533 interface for this processor and publishes
273 GB/s for its same-processor Halo platform. The arithmetic interface ceiling
is 273.056 GB/s. This is a nominal ceiling, not measured sustained bandwidth on
this computer in balanced mode. We use **160 and 200 GB/s** as sensitivity
assumptions; neither is a new hardware-counter result. Earlier isolated payload
probes reached roughly 170–226 GB/s, with substantial operation dependence.
CPU work, GPU work and I/O staging contend for this unified memory system.
See [AMD processor specifications](https://www.amd.com/en/products/processors/laptop/ryzen-pro/ai-max-pro-400-series/amd-ryzen-ai-max-plus-pro-495.html)
and [AMD platform specifications](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-pro-495.html).

For a round committing `E` output tokens across the streams:

```
required round time <= E / 40 seconds
transfer estimate   = traversed payload bytes / effective bandwidth
compute estimate    = useful dot-product FLOPs / achievable operation-specific FLOP/s
round time          >= max(transfer, compute), plus unhidden control and I/O
```

The byte and compute estimates overlap; they must not simply be added.
Different sequential kernels and host dependencies can nevertheless prevent
achieving even this optimistic aggregate roofline.

| Execution/yield | Output tokens per round | Round budget |
| --- | ---: | ---: |
| Four-stream autoregressive decode | 4 | 100 ms |
| Eight-row verifier, all eight outputs committed | 8 | 200 ms |
| Twelve-row verifier, all twelve outputs committed | 12 | 300 ms |
| Actual V6 mean acceptance/yield | 8.207 | 205.17 ms |

V6 actually verified **10.241 rows per round**, on average. Verified rows are
not output tokens: rejection consumes work without increasing throughput.
The platform's combined CPU/GPU/NPU TOPS cannot be treated as an available
GPU FP16 or quantized-kernel roof. The NPU is not executing this engine.

## What four streams can share

| Work | Sharing available | What is already implemented / limiting |
| --- | --- | --- |
| Dense attention/FFN projections | Same immutable weights across all query columns | MXFP8 decodes a loaded weight outside the column loop; AR4 and q8 already use one native pass |
| q9–q12 dense projections | Share more columns in one pass | Native partitions at eight columns; scoped HILO bypasses the second pass for four qualified matrix roles |
| Routed expert weights | Only queries choosing the same expert can share | Exact grouped two/three-query compact kernels; native FP4 and multiplicities above three retain fallback traversal |
| KV/indexer history | No sharing across unrelated streams | Separate addresses, visibility, scores and softmax; same-stream speculative queries may reuse reads but still require separate arithmetic |
| Vocabulary weights | Same immutable matrix | Existing batched binary shortlist plus BF16 rerank; already avoids the full BF16 vocabulary scan |
| Launches/control | Amortize some submissions across streams | Actual retained graph replay must work; a batching flag does not prove replay |

There is consequently no remaining fourfold dense-weight saving to claim over
our existing four-stream AR implementation. Four different streams are also
unlikely to choose the same experts by chance: with six of 384 experts per
stream, uniform independent routing gives **23.44 unique experts out of 24
route pairs**. That is only about 2.3% ideal payload reuse. Actual routing is
not uniform, so its overlap must be measured. Nearby speculative tokens from
one stream are the more promising source of repeated expert selection.

## Weight bytes and arithmetic

The prepared target has 40 layers, hidden width 5,120, expert intermediate
width 2,304 and six routed experts per query. Tensor-header inspection gives:

| Payload | Size / work |
| --- | ---: |
| All non-routed text-layer weights/state, excluding disk Engram tables | 7.406 GB |
| MXFP8 subset of those weights | 7.050 GB |
| MXFP8 subset covered by the four HILO roles | 4.271 GB |
| One compact routed expert: IQ2 gate/up plus Q2 down | 9.953 MB |
| One native FP4 routed expert | 18.801 MB |
| Compact experts for AR4: 24 distinct experts × 40 layers | 9.555 GB |
| Useful dense dot-product arithmetic per query | 13.949 GFLOP |
| Useful routed expert dot-product arithmetic per query | 16.987 GFLOP |

The dense total includes small norms and ancillary weights; it is a whole-pass
proxy, not a claim every byte is loaded at every boundary. Engram table lookups
remain separate I/O, not a 203 GB table scan per token. Input embeddings are
row lookups. The vocabulary path is also charged separately below.

Compact expert storage is calculated exactly as
`5120 × 2304 × (66 + 66 + 84) / 256` bytes. Arithmetic is still
`6 × 5120 × 2304` FLOPs per routed query/expert, irrespective of payload reuse.
All FLOPs here count a multiply-add as two operations and omit codec work.

Native q12 dense MXFP8 traversal is approximately twice its 7.050 GB payload;
qualified HILO roles reduce that proxy to **9.829 GB**, not 7.050 GB for the
entire model. Other dense formats and activation traffic are additional. The sensitivity
model charges non-MXFP8 weights once; repeated generic BF16/F32 projection
partitions are omitted, making it optimistic.
Scheduled Engram suboperations can change actual traversal counts.

Expert traffic depends on the route roster. If each stream keeps its six
experts across its two/three speculative queries, with largely disjoint expert
sets across streams, grouped compact traversal
can stay near 9.555 GB per round. With no reuse it rises to **19.110 GB at q8**
or **28.665 GB at q12**. Intermediate cases matter more than either extreme. Cross-stream overlap can
produce multiplicities above three, which currently fall back; fewer unique
experts therefore does not automatically guarantee lower implemented traffic.
A native FP4 overlay is larger and currently lacks this grouped traversal;
its traffic cannot be credited with compact-only reuse. V6 ended with 166
published native versions (3.121 GB), but that does not tell us their fraction
of timed route accesses.

## Independent KV and indexer work at 128K

DeepSeek is not attending densely to all 131,072 entries at every layer.
There are two raw-only layers, 18 ratio-two layers and 20 ratio-one layers.
Attention uses the raw 128-entry window plus up to 512 selected compressed
rows. Eight layers perform history index scoring: three scan ratio-two
history and five scan ratio-one history. Physical KV sources are layers
2/8/14/20; eight scoring layers reuse four physical index-key caches. Per
stream, physical compressed KV is about 320 MiB, index keys 80 MiB and raw
rings 5 MiB, excluding page rounding and other state. Repeated scoring passes
explain why logical traversal exceeds stored key bytes.

| Work per target query | Calculation | Result |
| --- | --- | ---: |
| Index rows scored | `3 × 65536 + 5 × 131072` | 851,968 |
| Logical index-key payload | `rows × 128 × 2 bytes` | 208 MiB |
| Index score dot products | `rows × 32 heads × 128 × 2` | 6.979 GFLOP |
| Attention rows consumed over 40 layers | `38 × (512 + 128) + 2 × 128` | 24,576 |
| Logical attention KV payload | `rows × 512 × 2 bytes` | 24 MiB |
| Attention QK and PV dot products | `rows × 64 heads × 512 × 4` | 3.221 GFLOP |

These are logical passes, not measured DRAM traffic. Attention reuses a staged
KV vector for QK and PV, but head tiles can reload it: source-derived operand
loads are approximately **58–116 MiB per query** with the relevant head-group
settings, before hardware cache effects. Indexer head tiling and repeated
scans also affect actual physical traffic. Top-k, softmax, maps, cache updates,
compressors and journals are not included in the dot-product FLOPs.

At 40 outputs/s without speculative waste, the logical index+attention payload
is about **9.73 GB/s**, and the dot products need **0.408 TFLOP/s**. Across q12,
it is 2.438 GiB of index passes plus 288 MiB of logical attention payload per
round. Independent KV is therefore important measured work, but its minimum
payload alone is not close to saturating 273 GB/s at the requested output rate.
Low effective kernel throughput and repeated launches can still make it costly.

Dense, routed and KV/indexer dot products together require about **1.65 TFLOP/s**
at 40 useful queries/s, or **2.05 TFLOP/s** with V6's verified/output ratio.
This is useful arithmetic only, not hardware utilization. Small quantized
kernels can be instruction/occupancy limited far below a large-GEMM peak.

## Payload sensitivity: is there room for 40 TPS?

This model includes the dense traversal proxy, compact experts, logical
index/attention reads, one ideally shared binary vocabulary scan, and a
1,024-row BF16 vocabulary rerank for each query. It omits activation writes,
repeated head loads, repeated non-MXFP8 projection passes, native overlays,
journals, draft weights/work and control.
It is an optimistic traffic screen, not a full runtime prediction or a strict
physical lower bound: cache hits can reduce logical traffic while reloads
increase it. The 160/200 GB/s assumptions apply to the complete screen, not
independent bandwidth budgets assigned to concurrent kernels.

| Round / expert assumption | Payload | Transfer at 160 GB/s | At 200 GB/s | Allowed round |
| --- | ---: | ---: | ---: | ---: |
| AR4, distinct experts | 18.06 GB | 112.9 ms | 90.3 ms | 100 ms |
| q8, stable same-stream experts, perfect acceptance | 19.07 GB | 119.2 ms | 95.4 ms | 200 ms |
| q8, no expert reuse, perfect acceptance | 28.63 GB | 178.9 ms | 143.1 ms | 200 ms |
| q12, stable same-stream experts, perfect acceptance | 22.87 GB | 142.9 ms | 114.3 ms | 300 ms |
| q12, no expert reuse, perfect acceptance | 41.98 GB | 262.4 ms | 209.9 ms | 300 ms |
| V6 width/yield, stable experts | 21.85 GB | 136.5 ms | 109.2 ms | 205.2 ms |
| V6 width/yield, no expert reuse | 36.76 GB | 229.7 ms | 183.8 ms | 205.2 ms |

At nominal 273.056 GB/s, the AR4 traffic estimate takes 66.1 ms. At an assumed
200 GB/s it consumes 90.3 ms, leaving under ten milliseconds for everything
omitted. **AR-only 40 TPS is marginal, not a comfortable batching prediction.**
Speculation creates a larger time budget, but only with sufficient acceptance
and useful expert reuse. With V6's yield and no expert reuse, payload alone
already exceeds the target budget at 160 GB/s and leaves only 21 ms at 200.

## What the measured profile says

The most recent complete four-active V6 sample emitted 238 tokens across 29
rounds: **14.800 aggregate TPS**, 554.06 ms/round. It had signature-admission
fallbacks and no useful retained replay; its longer cached continuation failed
allocation. Source fixes address these failures and separate bounded restore
and replay regressions pass. The cache-pressure engine fixture disables the
admitted arena; the owned replay fixture tests replay separately. Combined
full-engine cache churn plus admitted replay remains unproven, and a new full
serving result is still needed.

| Paired V6 host interval | Mean time |
| --- | ---: |
| Target dispatch through completion (`full_compute`) | 429.70 ms |
| Target graph construction | 18.69 ms |
| Target input setup | 40.24 ms |
| Engram wait, included in input setup | 36.60 ms |
| Target output read | 0.19 ms |
| Rest of round outside target step | 65.23 ms |
| Complete round | 554.06 ms |

`full_compute` includes host submission/completion and is **not a measured sum
of GPU kernel durations**. Engram wait must not be added to input setup again.
At unchanged yield, 40 TPS requires 205.17 ms, removing **348.89 ms**.
Keeping the 124.36 ms outside `full_compute` unchanged would leave only
80.81 ms for all target execution. That is not credible against the component
measurements; overhead and drafting must also improve.

The earlier real-weight four-row diagnostic with synthetic 128K histories
provides device attribution, although instrumentation forced eager execution:

| Device kernel family | Summed duration per q4 round |
| --- | ---: |
| Compact expert gate/up | 27.97 ms |
| Expert down | 23.57 ms |
| Other routed expert kernels | 9.36 ms |
| MXFP8 dense projections | 39.26 ms |
| Streaming attention | 22.02 ms |
| Attention indexed-row preparation | 7.39 ms |
| Exact paged indexer scores | 5.84 ms |

Diagnostic wall time was 201.38 ms. These are historical kernel sums, not a
current replay critical-path profile. Nevertheless, dense MXFP8 alone was only
19.5% of that wall time: even removing it completely would reduce that diagnostic
to about 162 ms, not the AR4 target of 100 ms. This is why additional dense
sharing alone is not an adequate strategy. It would also be incorrect to apply
this instrumented diagnostic's ratios as a new measured TPS result.

The new compact grouped FFN measures **95 ms at q8 and 122 ms at q12** when its
representative per-layer pipeline is multiplied by 40. This extrapolation assumes
the tested expert roster in every layer; it is not a whole-model profile.
Still, q12 FFN alone already uses 122 ms. Native overlays and less favorable
routes can increase it. The saved bytes do not remove its useful arithmetic.

If the old q4 attention/indexer/preparation cost scaled linearly to three query
positions per stream, q12 would consume roughly 106 ms in those families.
That is a sensitivity case, not a measured q12 total. Together with 122 ms FFN,
it exceeds V6's 205 ms budget even before dense weights and drafting. The
conclusion is **not** that KV needs another arbitrary 2× optimization; it is
that we must establish actual q8–q12 attention time and accepted yield before
claiming current components can meet 40 TPS.

## Implications for the next experiment

1. Measure the fixed replay path and actual four-active q8–q12 critical path.
   It must separate device kernel time, submission gaps, Engram waits and draft
   work. The old broken-replay run cannot establish the best possible executor.
2. Record expert multiplicity and native/compact route fractions during those
   same rounds. Synthetic stable rosters are not enough to predict reuse.
3. Preserve the already optimized independent KV path as the baseline. Look
   for avoidable copies/launch gaps and same-stream query reuse, not impossible
   cross-stream KV sharing. Reject packing schemes that cost more than they save.
4. Evaluate speculation by committed outputs per complete round. Current
   experimental batched drafting has failed numerical equivalence and remains
   private; its hypothetical savings are not included as achieved performance.
5. If the fresh profile is still above the budget, choose changes large enough
   to affect the measured bottleneck: remaining dense second passes, expert
   codec/arithmetic throughput, or serial draft/control work. Further four-stream
   sharing by itself is not a justification for small kernel tuning.

A possible 205 ms *budget allocation*, not a prediction, is 90 ms expert FFN,
50 ms other weight projections/head, 40 ms indexer+attention, and 25 ms total
remaining draft/control/Engram/journal work. These categories would need a new
matched critical-path profile to compare properly. In particular, the FFN
screen is already 95–122 ms, and V6 had 124 ms outside target compute. This
illustrates how substantial the remaining changes are; it does not demonstrate
a feasible implementation with the current kernels.

## Follow-up: same-stream raw-history batching is already implemented

Source inspection found the ordinary consecutive q2–q5 path already builds
one union of 127 old raw rows plus the new query rows, then uses overlapping
128-row windows while preserving chronological selection. The cohort currently
misses that eligibility because its global q8–q12 graph contains several slots.
Extending the existing schedule per slot could reduce raw gathers and attention
launches without inventing cross-stream history sharing. The current attention
kernel still assigns queries to separate workgroups, however: this alone does
not share compressed-KV loads or eliminate query-specific softmax arithmetic.

The relevant existing path is in `deepseek4_fused_verify.inc` around lines
1220–1486 and `deepseek4_graph.cpp` around line 4105. A cohort extension would
need the same physical-prefix and causal-visibility guards, chronological index
selection before later mutations, and a newly checked allocation union. The
straightforward per-slot extension is a launch/gather candidate, not evidence
of a twofold KV speedup. Actual q8–q12 profiling remains the priority.

## Follow-up: fixed verifier width as a replay-cache experiment

The existing B2 controller can be tested with fixed q3 using
`LUCE_DS4_SPEC_Q=3`, `LUCE_DS41_DRAFT_BLOCK_SIZE=2`,
`LUCE_DS4_ADAPTIVE_WIDTH=0` and `LUCE_DS4_CONFIDENCE_WIDTH=0`, retaining
all precision, draft/reference and strict target-verification settings. Four
interior active streams then normally form q12, although output tails and
forced closing can narrow it. This is a proposed A/B test, not a live V7 change.

V6's 29 four-active rounds verified 297 rows. Always using q12 in those round
positions would require 348 rows, **17.17% more target rows**, before allowing
for changed acceptance and round count. The potential benefit is fewer verifier
shape families competing for the bounded signature/executable cache; the cost
is verifying a second candidate when the confidence controller would omit it.
Slot mappings, context buckets and each stream's compressed-emission parity
can still produce multiple graph families. Even fixed q3 can have 16 parity
combinations across four streams; it does not guarantee a single replay graph.
The same B2 transformer is used, but candidate selection and later round seeds
can differ. Accepted tokens still require target verification. Actual replay
hits, complete-round latency and committed output yield decide whether it wins.

## Source and evidence anchors

- `runtime/src/deepseek4/column_projection.h`: eight-column native partitioning.
- `runtime/deps/llama.cpp/ggml/src/ggml-cuda/mxfp8.cu`: decoded-weight reuse.
- `runtime/deps/llama.cpp/ggml/src/ggml-common.h`: compact/native block sizes.
- `runtime/deps/llama.cpp/ggml/src/ggml-cuda/ds41-mixed-kernels/native/ds41_grouped_ffn.cuh`:
  exact two/three-query compact grouping and fallback ownership.
- `runtime/src/deepseek4/deepseek4_paged_cache.cpp`: F16 history storage.
- `runtime/deps/llama.cpp/ggml/src/ggml-cuda/ds4-indexer.cu`: exact score work.
- `runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn.cu`: selected-row attention.
- [Four-stream measurements](four-stream-128k-performance.md): HTTP rates,
  historical kernel attribution and V6 paired intervals.
- Grouped FFN evidence (archived: `docs/evidence/grouped-ffn-backend-2026-11-04`): full pipeline
  timings and correctness scope.
- Wider HILO evidence (archived: `docs/evidence/four-stream-graph/hilo-widths-8-12.json`).
- FFN instruction and prepack audit (archived: `docs/evidence/grouped-ffn-instruction-audit-2026-11-04/README.md`):
  why a full int8 decode cache is bandwidth-negative and what remains unmeasured.
- Local V6 source artifact:
  `~/ds41-benchmarks/four-stream-128k/cohort-target-v6/cold-native-round-analysis.json`.
