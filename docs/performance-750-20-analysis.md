# Current DS4.1 profile and a path to 750 / 20 TPS

Original profile measured 2026-10-22 on the AMD495/gfx1151 machine. The original
analysis below did not change the runtime. A subsequent matrix-operation campaign
implemented the changes recorded in the follow-up section; its measurements are
separate from the original traced breakdown.

## Assessment

**750 TPS prefill is a reasonable research target, but requires substantial GPU
improvements across several components. 20 TPS decode is a more demanding stretch
target, especially if it must hold when speculative acceptance is lower.** Neither
is established by the current measurements. There is no evidence here of a hard
hardware limit that rules them out, but there is also no measured replacement
kernel or serving configuration that already delivers them.

The fresh CPU-sampled control reproduced **510.36 TPS** for a complete cold 64K
prompt, **11.80 TPS** decode after that prompt and **14.77 TPS** on continuation.
Thus 750 needs about **1.47× throughput / 32% less prefill time**. Decode at 20 needs
about **1.70× throughput after the cold prompt**, or **1.35× on the high-acceptance
continuation**. Those correspond to about 41% and 26% less time per reported output.
These are one-active-sequence targets, not a promise of those rates for each of
two simultaneous requests.

The most useful new structural finding is that **native HIP graph replay is not
used by this build**. Decode submits thousands of small kernels per speculative
round. Reducing that submission work deserves investigation, but replay alone
cannot supply the required speedup: the measured GPU work itself remains too large.

## Matrix-operation follow-up, 2026-10-22

A subsequent bounded campaign tested shape-matched operators using synthetic
activations, independent correctness references and selected official matrices.
It implemented three changes, without loading the complete model for each
experiment:

| Implemented change | Measured component result | Scope |
| --- | --- | --- |
| Fuse compact expert gate/up projections with SwiGLU | Three-token all-compact routed projection pipeline: **1.379 → 1.181 ms, 1.17×**; half-native: **1.817 → 1.726 ms, 1.05×**. Single-token compact: **1.23–1.29×**. | Same IQ2/Q2 formats, Q8 activations and accumulation order. All 24 pipeline comparisons bit-exact. Excludes the outer shared/residual combine and sampling/journal work. |
| Improve five-column native MXFP8 scheduling | Conservative 300-repeat GGML graph measurements: query expansion **1.32×**, final attention output projection **1.24×**, grouped output projection **1.38×**. | Large five-column projections on gfx1151. Dominant two/three-column target projections retain their existing schedule. Exact weight decoding and F32 arithmetic retained. |
| Improve BF16 vocabulary-head occupancy | Auxiliary `256 → 129280`: **0.692 → 0.338 ms, 2.05×** at one column. Large `5120 → 129280`: **1.09× / 1.16×** at two/three columns. | Isolated kernel medians; no new precision boundary. F32 partial-sum order changes; sampled production outputs match F64 references with NMSE below 3e-14. |

These are different measurement boundaries, so their speedup factors must not be
multiplied or applied to the entire linear/FFN buckets. None establishes a
twofold improvement for all matrix operations.

### Integrated 64K result

The rebuilt runtime completed warmup, a full uncached 65,536-token prompt with
128 committed outputs, and a continuation with 65,663 cached tokens, nine new
prompt tokens and 64 outputs. Configuration and precision match the original
control: MTP, two configured slots/one active stream, 32 threads, 73,728 context
capacity and internal 4,096-row prefill batches. This run used neither GPU
tracing nor CPU sampling. No heavy CPU build or other GPU benchmark overlapped.

| Run | Cold prefill | Cold decode | Continued decode | Acceptance, cold / continued |
| --- | ---: | ---: | ---: | ---: |
| Earlier CPU-sampled control | 510.36 TPS / 128.4106 s | 11.80 TPS | 14.77 TPS | 0.750 / 0.976 |
| Integrated matrix changes | **499.09 TPS / 131.3118 s** | **10.06 TPS** | **10.67 TPS** | **0.580 / 0.630** |

**This run does not demonstrate an end-to-end speedup.** Cold prefill was 2.3%
slower; reported decode rates were also lower, with substantially lower
speculative acceptance. A different accepted token stream changes subsequent
work and continuation content. These single runs cannot assign the difference
to a particular kernel change, rule out regression, or establish how much is
workload/acceptance variation. The component A/B tests establish their own
narrow speedups; they do not override this server result.

Decode took 12.7295 s cold and 5.9976 s continued. Excluding the initial
prefill-produced output gives **9.977 and 10.504 TPS**, respectively. The latest
run therefore does not requalify a strict 500-prefill/10-post-prefill-output TPS
floor, and it is far from establishing 750/20. The continuation's
`decode_sample_complete` is true; its combined `performance_sample_complete`
is false by design because nine newly prefilled tokens are not a cold 64K
prefill sample.

For additional context, the cold cumulative diagnostic at round 32 reports
head **6.6 ms** and draft **9.6 ms**, versus **8.0 / 11.0 ms** in the earlier
control. Verification is **173.4 versus 170.4 ms**. These are partial-request
CPU-wall means over different rounds, not matched kernel A/B measurements or
an additive explanation of the final TPS. They suggest that improving the
smaller head/draft pieces has not established a faster verification-dominated
server. Another isolated tuning pass cannot be assumed to close the gap.

All three requests passed residency checks: all 7,680 baseline groups remained
available, with zero demand loads, waits, reclamation or process swap. Continued
KV reuse succeeded. Strict shutdown passed and GDB exited zero. The four
affected GPU fixtures pass (bulk FFN, adaptive batched FFN, compact gate/up,
MXFP8 output), as do 74 CPU checks. Six final production-path BF16 head probes
also pass their finite-output and sampled F64-reference checks. This is not a
repeat of every concurrent/pressure/learning qualification from the earlier
seven-case campaign, nor a new whole-model quality evaluation.

The compact [integrated result record](evidence/matmul-integrated-2026-10-22.json)
is also checked in. Evidence is under
`~/.cache/ds41-runs/matmul-optimization/`: `integrated/` contains the exact
launcher/configuration, results, request artifacts, process observations and
GDB log; `integrated-gpu-checks.log`, `cpu-checks.log` and
`final-bf16-head-checks.log` record the checks. Source at launch was `4fc403a`
(the uncommitted changes were documentation only). Binary SHA-256:
`d776775db64339abdd5f8a85cdb44fc11e5a5bb69632fa48be73d24729cbda2e`;
backend SHA-256:
`6d50e39f608bc12d4a180f2e070947259ab08301c1cd3797edaf3d2cd4aea3b0`.
The server is stopped. Investigation worktrees were archived and removed;
selected changes are committed on `master`.

The detailed reports preserve timing methods, correctness scope and rejected
experiments: [expert matmuls](expert-matmul-microbenchmarks.md),
[native FP8 projections](measurements/mxfp8-decode-2026-10-22/README.md),
[BF16 heads](measurements/bf16-head-2026-10-22/README.md), and
[bulk prefill screens](performance-bulk-tiles.md).

The campaign did **not** find a verified large prefill acceleration. Vendor
rocBLAS algorithm enumeration, physically transposed BF16 weights, native FP4
dot2 and tiny-query WMMA implementations did not justify production changes.
A wider bulk FFN tile regressed important cases; an exact three-magnitude IQ2
decoder lacked a convincing speedup against baseline drift and was left out.
An apparent 2.5× vendor improvement disappeared when a concurrent CPU build
ended. GPU benchmarks must be separated from heavy CPU compilation on this
shared-memory/package-power machine.

The dominant two/three-column query-expansion probe already reads roughly
43.25 MB of native FP8 payload per call in 0.191 ms, about **226 GB/s**. This is
effective payload bandwidth, not a hardware-counter measurement. Together with
the launch sweeps, it suggests limited bandwidth headroom for those operations;
it does not exclude cache or instruction bottlenecks. A further twofold gain is
not demonstrated. Fewer bytes, additional cross-token/request reuse or a different
precision policy are more substantial avenues than another launch tweak; hardware
counters would be needed to establish the limiting resource. The broader 750/20 targets still require improvements beyond
these verified component changes; the original budgets remain research targets.

## Measurement and comparison

Both runs used the same binary, official-checkpoint preparation, MTP, automatic
expert residency, 32 threads, two configured serving slots, one active request,
73,728 context capacity and 4,096-row internal prefill batches. The prompt has
65,536 independently counted tokens; none came from the prefix cache. Each cold
request generated 128 committed outputs. The continuation retained 65,663 tokens,
computed nine more and generated 64 outputs.

Expert storage retains the existing IQ2_XXS gate/up and Q2_K down compact baseline
with opportunistic native FP4 overlays; compressed KV remains F16. No diagnostic
memory allowance, host-reserve reduction or quantization change was used.

| Run | Cold prefill | Cold decode | Continued decode | Acceptance, cold / continued |
| --- | ---: | ---: | ---: | ---: |
| CPU-sampled control, no GPU tracing | **128.4106 s / 510.36 TPS** | **11.80 TPS** | **14.77 TPS** | 0.750 / 0.976 |
| GPU/API/ROCTx trace, also CPU sampled | 142.8800 s / 458.68 TPS | 10.58 TPS | 9.89 TPS | 0.800 / 0.745 |

The control agrees closely with the preceding 510.395 TPS qualification. Its
cold decode takes 10.8505 seconds and continuation takes 4.3343 seconds. Reported
TPS includes the first output supplied by prefill; excluding it gives 11.70 and
14.54 TPS respectively, so the result is not an artifact of that convention.

GPU tracing increased cold prefill time by about 11.3%. Decode acceptance also
changed, so its slowdown cannot be assigned entirely to instrumentation. This is
an adaptive mixed-precision runtime, not a fixed token-stream reproduction test.
**Do not apply a uniform overhead correction to the component numbers below.**
They are measured under tracing; the control supplies production-rate context.
In particular, traced GPU time can exceed the normal run's entire wall time.

Every case in both runs retained all 7,680 baseline groups, with zero expert demand
loads/waits, baseline reclamation and process swap. “Cold” means no cached prompt
KV, not a flushed filesystem or Engram cache. These runs do not establish cold-NVMe
performance for arbitrary prompts.

## What the work categories mean

A token is represented inside the model by a vector of numbers, called its
hidden state. Each layer updates that vector in two main ways: attention brings
in information from other token positions, and the feed-forward network (FFN)
transforms the resulting vector using learned weights. DS4.1 also selects which
history to attend to, routes tokens to experts, and mixes multiple residual
streams. The profile separates these jobs to show where time goes.

These are **execution buckets, not perfectly isolated mathematical operations**.
The trace groups GPU kernels by their enclosing GGML dispatch; a fused dispatch
can perform several operations. In particular, “linear” does not mean all matrix
multiplication in the model, and it does not mean work proportional to context
length. Expert FFN, attention and indexer scoring also contain matrix products,
but their specialized dispatches are counted separately.

| Category | What it computes | What distinguishes it |
| --- | --- | --- |
| **Linear work / other linear dispatches** | Learned projections: multiplying activation vectors by weight matrices, conceptually `y = W x`. This includes attention projections, shared FFN projections, output/vocabulary heads and associated conversions within these dispatches. Decode also includes draft-model and head work. | Primarily transforms features using model weights. It is distinct from the attention operation that searches and combines token history. “Other” excludes the separately counted routed-expert dispatches. |
| **Routed expert FFN** | The router selects experts for each token. Each selected expert computes gate and up projections, applies a nonlinear gate, then computes a down projection. Its contribution is combined using routing weights. | Only selected experts execute for a token. The bulk prefill path groups tokens by expert to process larger batches. Its bucket includes fused activation, routing and weight-decoding work executed inside those dispatches. |
| **Attention** | Compares a query with available keys, normalizes the scores and combines the corresponding values to retrieve information from history. DS4.1 uses its local/compressed history paths rather than treating all history as an ordinary dense KV array. | Reads token-dependent KV/history state. Its cost depends on the history actually visited, query count and attention layout. Producing queries/keys/values through learned projections is accounted for in their projection dispatches. |
| **Indexer scoring** | Uses a smaller query/key representation to score compressed history rows, helping choose which history the sparse attention path should examine. | Selects useful history; it does not produce the final attention output. Scoring is separate from the later top-k selection and from the full attention calculation. It is unrelated to choosing MoE experts. |
| **HC mixing** | Hyper-connection work mixes the model's multiple residual streams: it computes mixing/gating coefficients and combines the incoming state with sublayer results. | Controls how information moves between layers and residual streams. It is neither attention over tokens nor expert routing. The prefill table separates its identified mixing dispatches; the decode table includes them in “other GPU work.” |
| **Other GPU work** | Normalization, top-k selection, activation/elementwise operations, tensor layout changes and copies that fall outside the preceding dispatch groups. | Supporting work can require many small launches and memory passes even when its arithmetic is small. Operations already fused into another bucket are counted there instead. |
| **Outside kernel execution** | Time in the measured phase when no traced GPU kernel is executing: this can include transfers, host submission, scheduling, synchronization gaps and profiler overhead. | A wall-time remainder, not another GPU math operation and not a direct measurement of pure CPU dispatch cost. A synchronization API can also overlap GPU execution, so its API duration must not be added again. |

For example, attention first needs learned projections to form its inputs
(**linear**), may score and select useful compressed history (**indexer scoring**
and **top-k**), and then reads and combines that history (**attention**). The layer
also runs shared and routed feed-forward paths (**linear/shared FFN** and
**expert FFN**) and updates its residual streams (**HC mixing**). This is a
conceptual dependency guide, not an assertion that the implementation executes
each bucket once in that exact order; fusion and DS4.1's staggered mixing change
the actual schedule.

Two distinctions matter when interpreting the bottlenecks:

- **Shared FFN versus routed experts:** shared weights process every token;
  routed weights process the subset sent to each expert. Both do gate/up/down
  computation, but the profile puts shared projections in linear work and
  specialized routed computation in expert FFN. Adding the two measures more of
  the model's feed-forward cost than either bucket alone.
- **Indexer versus MoE router:** the indexer selects historical positions for
  attention; the router selects neural-network experts for the current token.
  They select different things and do not replace one another.

During **prefill**, thousands of query tokens can be processed together, making
large batched matrix operations important. During **decode**, there are only a
few new query tokens per speculative round, but they consult an already long
history. Weight access, KV/indexer reads and many small launches can then become
more prominent. The draft proposes tokens and the target verifies them; both
contribute work, while only committed output tokens count toward TPS. That is
why the decode table measures milliseconds per round before converting to TPS.

Engram lookup and expert loading are additional storage activities, not synonyms
for attention or FFN math. Engram retrieves learned lookup-table data through
asynchronous workers. Expert loading makes weight versions resident; expert FFN
then computes with those weights. This trace had no expert demand loads or waits,
so the FFN time is not time spent waiting for experts to arrive from NVMe. The
storage and overlap limits are discussed below.

## Where prefill time goes

The following is the complete cold-prefill trace envelope, including request
setup and the final held-back token. It is 143.308 seconds versus the native
prefill timer's 142.880 seconds. Kernels occupy 137.436 seconds. Their summed time
and union differ by only 44 microseconds, so adding these GPU buckets is valid
for this recorded workload.

The right-hand column is **one proposed allocation**, not a prediction or a
claim that each improvement is available. It totals the 87.381-second budget
required for 65,536 / 750 TPS, including the outside-kernel allowance.

| Component | Measured traced seconds | Example 750 TPS budget, seconds | Required speedup |
| --- | ---: | ---: | ---: |
| Bulk routed expert FFN, including fused work/routing | 52.873 | **31.0** | 1.71× |
| Other linear dispatches: projections, shared FFN, heads and conversions | 37.899 | **24.0** | 1.58× |
| Attention dispatches | 28.430 | **19.0** | 1.50× |
| Indexer scoring | 3.487 | **2.3** | 1.52× |
| HC mixing | 4.962 | **3.2** | 1.55× |
| Other GPU work: norms, layout/copy, top-k and elementwise | 9.784 | **5.0** | 1.96× |
| Outside kernel execution: transfers, submission, scheduling and waits | 5.872 | **2.881** | 2.04× |
| **Total envelope** | **143.308** | **87.381** | **1.64× traced** |

Normal production needs about **41.03 seconds** removed from 128.4106 seconds.
The traced envelope needs 55.93 seconds removed; the distinction is why the table
is a conservative budgeting exercise rather than a normal-build prediction.

The first three GPU buckets consume **86.7% of GPU kernel time** (83.2% of the
traced prefill envelope). Even
eliminating all outside-kernel time would save only 5.87 seconds in this trace.
Attention alone is smaller than the normal 41-second gap. Optimizing only the
FFN would require a very large improvement, not a few-percent tile tweak.

Some representative kernels show where the large GPU buckets originate:

| Kernel, shortened name | Calls | Total seconds | Median call, ms |
| --- | ---: | ---: | ---: |
| D512 streaming attention, 2 groups / 16 waves | 308 | 27.147 | 91.508 |
| Routed fused gate/up GLU, BN128 | 340 | 25.223 | 76.719 |
| Routed down projection, BN128 | 340 | 15.525 | 47.184 |
| Routed fused gate/up GLU, BN64 | 340 | 4.851 | 13.596 |
| Prefill indexer WMMA | 53 | 3.473 | 64.424 |

All BLAS-named `Cijk` kernels together account for 30.025 seconds. This is part
of the dispatch buckets, not additional time. Standalone dequantization kernels
account for 1.446 seconds, but that is **not total quantization overhead**:
weight decoding inside fused FFN kernels is not separately timed. Removing a
visible cast or standalone dequantizer cannot plausibly supply the whole target.

## Linear work split by matrix shape and vocabulary output

The linear bucket contains substantially different workloads. A hidden-state
projection maps one feature vector to another; a vocabulary head expands a
feature vector into **129,280 token logits**, from which the sampling or
verification path obtains token probabilities. The latter has a much wider
output and is worth tracking separately. The projection computes the logits;
softmax/normalization and token selection are subsequent operations, not part
of the matrix multiplication itself.

The existing trace records operand shapes. Correlating each kernel to its HIP
launch and enclosing `MUL_MAT` dispatch gives the following subdivision of the
same linear totals used above; these are **not additional costs**.

| Linear subgroup | Cold prefill GPU seconds | Cold decode GPU ms/round | Share of decode linear time |
| --- | ---: | ---: | ---: |
| Near-square: input/output feature dimensions within 2× | 6.9837 | 10.431 | 16.9% |
| Full-vocabulary output projections | 0.0054 | 15.463 | 25.0% |
| Other rectangular matrix dispatches | 30.9102 | 35.943 | 58.1% |
| **All linear dispatches** | **37.8993** | **61.837** | **100%** |

“Near-square” is an explicit shape rule, not a model-defined category: the larger
of the matrix's input and output feature dimensions must be at most twice the
smaller. It describes the projection matrix, not the activation batch. Here that
group is the `8192 → 5120` MXFP8 projection. A single-token or few-token decode
can still give that nearly square weight matrix a very skinny activation matrix.

The vocabulary subgroup contains these BF16 operand shapes:

| Projection, input features → output logits | Cold decode GPU ms/round |
| --- | ---: |
| `5120 → 129280` | 13.013 |
| `256 → 129280` | 2.450 |
| **Combined** | **15.463** |

Both are counted because the decode linear bucket includes target and auxiliary
head work. Output width identifies a full-vocabulary projection; it does not by
itself identify which speculative stage invoked each call. These times include
all kernels attributed to those projection dispatches, including any associated
conversion kernels, but exclude separately dispatched softmax and sampling.

### Where the rectangular projections are used

The following expands the representative size table with actual cold-decode
usage. The denominator is **127 committed outputs from the 55 traced rounds**;
the first output supplied by prefill is excluded. Times are summed GPU kernel
time attributed to these dispatches divided by those 127 outputs, not the
latency of one isolated matrix multiplication.

| Input → output features | Use in the model | Matrix elements / FP8 payload per instance | Matrix dispatches per committed output | Projected token rows per committed output | GPU ms per committed output |
| --- | --- | ---: | ---: | ---: | ---: |
| `1280 → 32768` | Attention query expansion (`attn_q_b`): expands the low-rank query into 64 heads × 512 features. | 41.94M / 40 MiB | 18.62 | 52.17 | **3.893** |
| `5120 → 2304` | Shared FFN gate and up projections; two distinct learned matrices of this shape. | 11.80M / 11.25 MiB each | 37.24 combined | 104.33 combined | **2.744** combined |
| `2304 → 5120` | Shared FFN down projection: returns its gated intermediate vector to hidden-state width. | 11.80M / 11.25 MiB | 18.62 | 52.17 | **1.226** |
| `5120 → 1280` | Attention query compression (`attn_q_a`), before normalization and query expansion. | 6.55M / 6.25 MiB | 18.62 | 52.17 | **0.740** |
| `5120 → 512`, MXFP8 | Attention KV projection; this shape also occurs in history-compressor projections/gates. The shape bucket aggregates those uses. | 2.62M / 2.5 MiB | 19.92 | 58.14 | **0.405** |
| `5120 → 512`, BF16 | Additional KV/compressor-family dispatches of the same dimensions retained in BF16; listed separately from the MXFP8 bucket. | 2.62M / **5 MiB at BF16** | 7.99 | 7.99 | **0.213** |
| Eight groups of `4096 → 1024` | First attention output projection (`attn_output_a`): compresses each group of eight 512-wide attention heads before the final output projection. | 33.55M / 32 MiB across eight groups | 18.62 grouped calls | 52.17 grouped token rows | **3.566** |

Sizes exclude quantization scales and padding. These are representative shapes,
not every rectangular operation; together they account for **12.787 ms per
committed output**. The whole rectangular bucket is **15.566 ms/output**, and the
whole linear bucket is **26.780 ms/output**. Other rectangular work includes
indexer projections, HC coefficient projections, routers and auxiliary-model
operations. For comparison, the nearly square `8192 → 5120` projection is the
second attention output projection (`attn_output_b`): it combines the eight
1024-wide group outputs back into the model's 5120-wide hidden state.

The frequency columns need care:

- A **dispatch** is one GGML matrix operation submitted for an activation batch;
  it can launch multiple GPU kernels. Counts here are unique dispatch markers,
  not raw kernel counts.
- **Projected token rows** count how many activation vectors those dispatches
  process, summed across layers and speculative stages. They include draft and
  verification work, including proposals that do not become committed outputs.
  Consequently these are measured amortized costs, not architectural counts for
  a hypothetical non-speculative forward pass.
- The repeated 18.62 calls/output is 2,365 calls divided by 127 outputs, or 43
  calls per round. For these common layer projections that matches the 40 target
  layers plus three auxiliary layers. Batching explains why the corresponding
  row count is larger than the call count.
- The grouped output projection processes eight matrices per grouped call.
  Its 18.62 grouped calls correspond to about **148.98 individual group matrix
  applications/output**; the grouped row column does not multiply by eight.
- Identical shapes can serve several purposes. In particular, the `5120 → 512`
  measurements are shape/dtype totals, not a separately measured split between
  KV construction and compressor work. The source establishes those uses but
  the recorded dispatch labels do not consistently preserve weight names.

These call and row counts were added to the retained per-shape analysis. The
mapping follows `build_mla_qkv_projection`, `build_mla_output_projection`, the
shared FFN construction in
[deepseek4_graph.cpp](../runtime/src/deepseek4/deepseek4_graph.cpp), and the
checkpoint dimensions validated in
[deepseek4_loader.cpp](../runtime/src/deepseek4/deepseek4_loader.cpp).

The very small prefill vocabulary cost is expected for this serving workload:
the server needs the next-token logits at the end of the prompt, rather than a
full-vocabulary distribution for all 65,536 input positions. Decode repeatedly
needs output distributions for generation and speculative verification. Thus
accelerating the vocabulary head could materially help decode, while making
little difference to this prefill result. Even eliminating its measured cost
entirely would save only 15.46 ms from the 219.89 ms traced decode round; it
cannot alone close the gap to 20 TPS.

This subdivision reuses the recorded trace, without a new inference run.
It uses unique HIP correlation IDs and same-thread enclosing dispatch intervals,
clips kernel durations to the original phase boundaries, and divides decode by
its 55 rounds. The sums reproduce the original linear buckets. The reproducible
[analysis script](/home/llm-server/.cache/ds41-runs/profile-750-20/linear-shapes/analyze.py)
and [per-shape results](/home/llm-server/.cache/ds41-runs/profile-750-20/linear-shapes/results.json)
are retained with the profiling evidence. Shape thresholds are analytical labels,
not changes to runtime dispatch or new performance budgets.

## Decode: a round is not a token

The cold request's trace contains **55 speculative rounds**, committing 127 outputs
after the initial prefill-produced output: **2.309 outputs per round**. The round
envelope is 12.0939 seconds, or **219.89 ms/round**. Continuation contains 28 rounds
and 63 subsequent outputs: **2.25 outputs/round**, at 230.98 ms/round. These yields
are specific to the traced runs; they must not be silently transferred to the
control's higher-acceptance continuation.

At the observed yields, 20 TPS requires a round within **112.5–115.5 ms**. Here is
an illustrative **111 ms** allocation, sufficient for about 20.3 TPS at a yield
of 2.25. Again, these are engineering targets, not demonstrated improvements.

| Component | Cold trace, ms/round | Example budget, ms/round | Required speedup |
| --- | ---: | ---: | ---: |
| Linear work, including target and draft/head work | 61.84 | **36** | 1.72× |
| Adaptive expert FFN | 52.07 | **30** | 1.74× |
| Attention | 29.41 | **17** | 1.73× |
| Indexer scoring | 12.68 | **7** | 1.81× |
| Other GPU work, including HC/layout/elementwise | 21.86 | **11** | 1.99× |
| Outside kernel execution | 42.03 | **10** | 4.20× |
| **Total** | **219.89** | **111** | **1.98× traced** |

The cold trace spends **177.85 ms/round executing GPU kernels**. Even making all
outside-kernel time free would give only about **13.0 TPS at the observed yield**.
That is a bound within this instrumented workload, not an absolute hardware limit.
It does establish that eliminating host submission gaps alone is insufficient.

Speculative yield changes the required latency substantially:

| Committed outputs per round | Round budget for 20 TPS |
| ---: | ---: |
| 2.0 | 100 ms |
| 2.25 | 112.5 ms |
| 2.5 | 125 ms |
| 3.0 | 150 ms |

The formula is `TPS = committed outputs per round / seconds per round`.
Increasing proposal width is not free: it increases draft, verification, attention,
expert and journal work and can lower acceptance. A higher yield must be measured
with its new round cost. The already high-acceptance control continuation also
shows why “improve acceptance” is not a complete route to 20 TPS.

As a separate stage view, the cold trace's cumulative diagnostic at round 32
reports roughly **199.8 ms verification**, **12.1 ms draft**, **8.8 ms head**,
0.7 ms apply and 0.3 ms feature handling per round. This is a partial-request
CPU-wall diagnostic, not another additive GPU breakdown. It suggests target
verification dominates; making the draft and head free would still be far from
halving the round. The linear bucket above already includes their kernels.

## Dispatch, CPU, transfers and NVMe

There are **288,055 GPU kernels over the 55 cold decode rounds**: about **5,237
kernels/round**. Corresponding HIP calls include 247,286 `hipLaunchKernel` and
49,392 `hipMemcpyAsync` calls. Continuation is similar at about 5,275 kernels/round.
Many are small layout, copy, repeat and elementwise operations; kernel count alone
must not be confused with time in large GEMMs.

There were **zero `hipGraphLaunch` and zero `hipStreamBeginCapture` calls**.
[AMD495.cmake](../cmake/AMD495.cmake) forces `GGML_HIP_GRAPHS=OFF`. Even if enabled,
[the backend's replay gate](../runtime/deps/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu)
requires no installed expert-demand provider, while
[registry binding](../runtime/src/deepseek4/expert_registry_memory.cpp) installs
one for the adaptive service. Cached GGML graphs and metadata reuse therefore
**do not mean native HIP graph replay**. This is a structural opportunity, not
an instruction to remove a safety condition.

A resident replay path would have to preserve expert leases and version changes,
pressure-triggered eviction/demand loading, KV updates, observed-input sampling,
cancellation and multi-stream scheduling. Stable resident subgraphs with a guarded
fallback are more credible than assuming the whole adaptive model can be captured
unchanged. Any capture workspace must remain physically admitted. This report
does not qualify such a path or change the flags.

The control has 15,602 cold-request CPU samples; **93.9% of leaf samples are in
HSA**, and 97.2% of callchains include HSA. Synchronization callpaths are common.
Only 1.3% have a server-binary leaf. This is on-CPU sampling, not wall-time
attribution; many HSA symbols are unresolved, and high HSA CPU usage is not proof
of expensive CPU model math. Under tracing, approximately 80% of cold callchains
include the profiler, reinforcing the need for the separate control.

For scale, traced cold prefill records 11,608 `hipStreamSynchronize` calls and
3,031 `hipMalloc` calls. Decode records 5,144 stream synchronizations. Their API
wall durations include GPU waits and overlap GPU execution; **do not add them to
kernel time or count them all as removable CPU cost**.

Copy-engine activity adds 0.128 seconds outside the prefill kernel union and
0.108 seconds across cold decode. Thus the cold decode's 42.03 ms/round outside
kernels contains about 1.97 ms transfer activity and 40.07 ms outside both measured
kernel and copy execution. That remainder includes host/runtime scheduling and
instrumentation; it is not a measured pure dispatch cost.

The control's sampled cold request charged only **0.40 MiB of physical reads**
to `/proc` I/O accounting, versus about 216 MiB of `rchar`; no expert demand loads
or waits occurred. Engram reads run on asynchronous workers. This workload gives
no evidence that expert NVMe loading is the main speed limiter. Buffered/page-cache
reads and asynchronous-I/O accounting limit what these counters prove; no block
trace or cold-cache experiment was performed. GPU trace-file writes are profiler
output, not model spills.

## What would make the targets credible?

1. **For decode, investigate resident graph replay and fewer tiny operations.**
   The launch count and disabled replay justify this before more isolated 2%
   kernel tweaks. A meaningful result would reduce outside-kernel time toward
   10–15 ms/round and also remove small GPU operations. That still needs faster
   linear, FFN and attention work to reach the low-yield 111 ms budget.
2. **For prefill, seek materially better FFN and projection dataflows.** A budget
   near 31 seconds FFN and 24 seconds other linear work requires much more than
   selecting a nearby launch geometry. Use actual routing distributions: existing
   4K-versus-3K screens improved some occupancies by 16–20% but regressed another.
   Prior complete compact-FFN hipBLASLt screens were 2.5–3.6× slower, and the tested
   existing dense WT2 engines also lost. Those results reject particular tested
   replacements, not every library or future kernel; there is no known drop-in
   library setting that supplies the needed gain.
3. **Treat attention/indexing as substantial work, not the sole answer.** The
   previous six-variant 4K attention sweep found no useful improvement. Reaching
   the proposed budgets needs a better algorithm/layout or fusion, rather than
   assuming another head-group/wave selection will save tens of seconds.
4. **Use net speculative yield, not acceptance alone.** Record committed outputs,
   proposals, round count and round latency together. Longer windows or a better
   draft might relax the GPU budget, but the current measurements do not establish
   that benefit. A stable 20 TPS floor across lower-acceptance prompts is appreciably
   harder than reaching it on a favorable continuation.

These budgets assume the current model/precision and design features are retained.
Skipping experts, disabling adaptive ownership or quietly reducing numerical
quality would establish a different result. New quantization or KV precision is
another research direction with its own quality and performance qualification,
not a free saving assumed here. Timing alone also cannot separate DRAM bandwidth,
cache behavior, matrix throughput and instruction/addressing bottlenecks within
a fused kernel. No DRAM-throughput or instruction hardware counters were collected;
the GPU+NPU marketing TOPS sum is not an inference throughput estimate.

**My recommendation is to keep 750 TPS as a meaningful medium-term prefill target
and 20 TPS as an acceptance-qualified decode stretch target.** First establish a
safe resident replay/fusion path and a measured large GPU-kernel improvement.
Without those, the profile does not support promising either target through
routine tuning. A staged evaluation around 600–650 prefill and 15–17 decode TPS
would test whether the necessary trajectory exists before a broader rewrite.
No implementation work was performed for the original profile analysis. The
subsequent matrix-operation campaign is recorded separately above.

## Evidence, reproducibility and limits

Artifacts are under `/home/llm-server/.cache/ds41-runs/profile-750-20/`:

- [Normal control and workload results](/home/llm-server/.cache/ds41-runs/profile-750-20/normal/results.json),
  with CPU callchains, per-thread I/O and `perf-analysis.json` in that directory.
- [GPU dispatch/kernel/phase analysis](/home/llm-server/.cache/ds41-runs/profile-750-20/gpu/analysis.json)
  and [every kernel's count, total and p50/p90/p99 duration](/home/llm-server/.cache/ds41-runs/profile-750-20/gpu/kernel-breakdown.csv).
- [Illustrative component budgets](/home/llm-server/.cache/ds41-runs/profile-750-20/component-budgets.json),
  [copy analysis](/home/llm-server/.cache/ds41-runs/profile-750-20/gpu/copy-analysis.json),
  and raw HIP/HSA/kernel/ROCTx CSV files beside them.
- [Perfetto trace](/home/llm-server/.cache/ds41-runs/profile-750-20/gpu/server_results.pftrace)
  for timeline inspection. No web server was started.

`normal/run.py` and `gpu/run.py` preserve exact collection commands and resolved
configuration. Both recorded source HEAD `c084b9e` and binary SHA-256
`632439b81299f2fcc97ae2b23d625818fa649c4ec39b1b9e5d18582123169860`.
The host `/opt/rocm/lib` HIP runtime was verified from process mappings. A fresh
SDK timestamp bracket establishes `CLOCK_MONOTONIC` for trace alignment.
GPU categories are correlated GGML dispatch groups and can include fused nodes;
source-name kernel families alone do not prove a mathematical component. The
full CSV preserves the original grid/workgroup and register/LDS dimensions.

The control completed strict shutdown with GDB exit zero. In the GPU run,
rocprofv3 intercepted SIGTERM, finalized the CSV/Perfetto files, chained the signal
handler and ended with SIGTERM/GDB status 255. All three workload cases completed
successfully before that signal, every case passed residency/swap checks, no
workspace-detach diagnostic was found, and the parser accepted the complete CSVs.
That run supplies trace evidence, **not a new clean-shutdown qualification**.
Both inference processes are stopped. These are representative single runs, not
confidence intervals or universal prompt/quality guarantees. The original profile collection did not modify server source,
kernels, build settings or numerical configuration; the later matrix-operation
changes have their own evidence above.
