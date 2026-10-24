# DS4.1 performance and a path to 750 / 20 TPS

Updated 2026-10-24 from the latest completed normal server run. Latest and best
observed joint candidates are distinguished below. Historical component tables
are unchanged and must not be scaled into a new kernel profile.

## Qualified fixed-suite assessment

The current fixed four-sequence suite passes the clarified 17/500 gates:
**17.024515302 TPS** pooled sustained decode (1020/59.9136 seconds),
**506.338307016 TPS** pooled full 64K prefill and **503.014896413 TPS** minimum
individual prefill. All four cases completed 65536 freshly prefilled tokens
and 256 outputs; the cached follow-up is excluded. Arithmetic mean decode
17.104603417 TPS is separate from the authoritative pooled formula.

The margin is only 0.1442%; individual decode rates are 16.678767/19.174807/
16.101331/16.463509 TPS. This is one fixed workload suite, not a guarantee for
all prompts or concurrent traffic. Strict target settings, source weights,
normal publication and power policy remain unchanged; zero swap, matching four
payload hashes and GDB0 passed. See [qualified evidence](performance/blockwalk-diverse64k-qualified-evidence.md).

The aspirational 750/20 target remains unmet: pooled prefill needs 48.12% more
throughput, decode 17.48%. Required times are 349.5253 seconds for 262144 prefill
tokens and 51 seconds for 1020 decode outputs, removing 168.1997 and 8.9136 seconds
from 517.7250/59.9136. Historical component tables below are unchanged and cannot
be scaled into a fresh component profile.

| Work in the fixed suite | Current rate | Target rate | Current total time | Required total time | More throughput needed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 262,144 prefill tokens | 506.34 TPS | 750 TPS | 517.7250 s | 349.5253 s | 48.12% |
| 1,020 post-prefill outputs | 17.0245 TPS | 20 TPS | 59.9136 s | 51.0000 s | 17.48% |

Across 502 decode rounds the committed yield is 2.0319 outputs/round. Keeping
that yield fixed, 20 TPS requires the average round to fall from **119.35 ms to
101.59 ms**, saving **17.76 ms**. This is an overall budget, not evidence that a
particular component can provide that saving. Acceptance and width mix may
change with future optimizations, so the yield assumption must remain explicit.

The qualified manual B2 profile is now delivered through `scripts/serve.sh` for
strict MTP with two configured slots. All 92 runtime policy settings match the
passing run; configuration tests and the schema-only launch check pass. The
server is stopped and no autostart was installed.

## Previous fixed-suite assessments

These are superseded historical decisions, not the current qualification status.

The current acceptance scope is a fixed, preselected set of four distinct
65,536-token sequences, 256 completed outputs each. Sustained decode pools
1020 post-prefill outputs divided by 60.5718 native decode seconds:
**16.839519 TPS**. The separately reported arithmetic mean is 16.898701 TPS.
Full prefill pools 262144 tokens/517.9998 seconds = **506.069693 TPS**, and
all individual prefills pass 500 (minimum **502.080767 TPS**).

The 17/500 goal is not complete: pooled decode needs 0.953% more throughput.
The 750/20 aspirational gaps for this same suite are 48.20% prefill throughput
and 18.77% decode throughput; required times are 349.5253 seconds prefill and
51 seconds decode, removing 168.4745 and 9.5718 seconds respectively.
Individual decode rates are 16.821690/18.596985/16.143736/16.032392 TPS.
No source weights or quality contract changed, no profile is promoted and no
completion notification was sent. See [fixed-suite evidence](performance/diverse64k-normal-evidence.md).
The latest B3/paired qcap4 trial is slower at **16.698645 TPS pooled decode**,
with prefill **506.490922 TPS** and minimum **502.607136 TPS**. B2 remains best,
not promoted. B3 needs 1.805% more throughput for 17; its 750/20 throughput gaps
are 48.08%/19.77%. See [B3 evidence](performance/b3-diverse64k-normal-evidence.md).
The following two-case comparisons are historical and do not replace this suite.

## Historical two-case assessment and measured server rates

The former requirement that both individual decode cases pass was superseded by
the user-approved pooled diverse-suite gate. Unmet/no-promotion and latest/best
labels below refer only to that historical comparison.

The latest candidate is
`decode17-b2-qcap3-norm-signature-normal-v1`, with native B2 proposals,
paired qcap3, exact static norm mirrors and buffered signatures, transaction-owned Engram prefix overlap and
exactly preserved F16 masks. It measured a complete uncached 65,536-token prefill, 128 cold
outputs and a 64-output continuation. Continuation reused 65,663 cached tokens
and prefilled nine new tokens. Two slots were configured, with one active stream,
32 CPU threads and a 73,728-token context capacity. Decode rates below exclude
the first output supplied by prefill.

| Profile | Cold prefill | Sustained cold decode | Sustained continued decode |
| --- | ---: | ---: | ---: |
| Normal effective-block-2, fixed q3 | 518.618 TPS | 15.825 TPS | 19.012 TPS |
| Paired confidence q2/q3, two-entry cache | 516.448 TPS | 15.805 TPS | 18.579 TPS |
| Paired confidence q2/q3, four-entry cache: best observed joint candidate, not promoted | 518.980 TPS | 16.755 TPS | 17.944 TPS |
| Earlier: paired B2 / four-entry cache / early cohort prefetch | 515.093 TPS | 16.209 TPS | 14.350 TPS |
| Earlier: B2 prefix overlap + F16 masks | 510.603 TPS | 17.075 TPS | 16.093 TPS |
| Earlier: native B3 / paired qcap4 / four-entry cache | 515.260 TPS | 16.612 TPS | 21.638 TPS |
| Earlier: native B3 / paired qcap4 / six-entry cache | 514.010 TPS | 16.182 TPS | 16.451 TPS |
| Earlier: native B3 / fixed qcap4 / six-entry cache | 511.106 TPS | 14.535 TPS | 16.698 TPS |
| Latest: native B2 / paired qcap3 / norm mirrors / buffered signature, best joint, not promoted | 517.262 TPS | 16.850 TPS | 20.956 TPS |

The latest candidate is the best observed joint configuration, but still fails
cold 17 TPS by 0.89%; continued and prefill pass. No profile is promoted. These
whole-profile observations do not isolate mirror or signature speedups because
acceptance trajectories and expert rosters differ. Both decode cases must pass
together; separate configurations cannot be combined. See the
[latest audit](performance/norm-signature-normal-evidence.md).

Target weights/codecs, exact indexer and strict greedy acceptance remain
unchanged. The effective two-state block changes proposal generation only;
immutable checkpoint geometry remains five, and the target verifies every
accepted proposal. Shared maps, seed read-ahead, admitted replay, fused routing,
reference-linear arithmetic and the 1,024-candidate draft shortlist are enabled.
Native replacement and route normalization remain disabled. The OS profile is
balanced; no OS or chassis power setting was changed.

The latest run passed functional checks, actual block-2/qcap3 execution, replay, zero
swap, normal expert publication and clean GDB shutdown, with no profiling or
capture instrumentation. Cold decode emitted 127 subsequent outputs in 60 rounds;
continuation emitted 63 in 22 rounds. Prior four-entry counts were 56 and 25.
Different acceptance yields and native expert rosters limit attribution to an
individual optimization. These are single-stream measurements on this workload,
not a guarantee for every prompt or concurrent stream. See the
[current campaign](decode17-campaign.md).

## Historical two-case gap to 750 prefill / 20 decode TPS

| Phase | Measured rate | Target | Further throughput gain | Time reduction |
| --- | ---: | ---: | ---: | ---: |
| Complete cold 64K prefill | 517.262 TPS | 750 TPS | 1.450× / +45.0% | 31.0% |
| Post-prefill cold decode | 16.850 TPS | 20 TPS | 1.187× / +18.7% | 15.8% |
| Post-prefill continued decode | 20.956 TPS | 20 TPS | 0.954× / already passes | already passes |

| Phase | Measured time | Target time | Time to remove |
| --- | ---: | ---: | ---: |
| 65,536-token cold prefill | 126.6979 s | 87.3813 s | 39.3166 s |
| 127 subsequent cold outputs | 7.5371 s | 6.3500 s | 1.1871 s |
| 63 subsequent continuation outputs | 3.0063 s | 3.1500 s | already passes |

Latest decode costs **59.35 ms per subsequent cold output** and
**47.72 ms per subsequent continuation output**, versus 50 ms for 20 TPS.
Times and gaps are calculated from the latest original `results.json`, using
127/63 post-prefill outputs. These end-to-end rates do not establish new
per-component budgets. The historical component evidence below remains unchanged.

## Historical component evidence and profile boundary

| Measurement | Latest component result | What it establishes |
| --- | --- | --- |
| Native binary vocabulary head, 1,024 BF16 rerank candidates | 0.678 ms median; 551/551 captured winners | Component qualification; eligible greedy MTP decode use also passed HTTP qualification. This is not a newly measured whole-model linear-work total. |
| Original indexer scorer + top-512, real 64K-context capture | 0.242 ms | Matched reference for one query over 32,868 logical compressed rows, 32 heads, width 128. |
| Binary indexer → 16K original-score candidates | 0.460 ms; 500/512 selections recovered | Complete pipeline is about 1.90× slower on this capture; selection recall is not a model-quality percentage. |
| Binary indexer diagnostic GPU phases | About 0.036 ms pack + 0.155 ms scan + 0.122 ms rerank + 0.053 ms selection | Profiled component medians; profiler overhead and other kernels make these distinct from the unprofiled pipeline latency. |

See [vocabulary evidence](vocab-lookup.md),
[indexer replay](measurements/indexer-real64k-wmma-final.json) and
[indexer component profile](measurements/indexer-real64k-wmma-profile.json).
Wide prefill batches still use the original scorer. An eligible one-token tail
can use binary indexing. No large prefill acceleration was established.

The whole-model prefill/decode component tables below remain the **last measured
whole-model breakdown**, from the earlier matrix campaign. Their bucket times,
launch counts, rectangular-projection frequencies, round yields and per-component
speedup ratios are historical measurements, not estimates of the current binary.
In particular, the current linear bucket cannot be obtained by subtracting a
vocabulary microbenchmark saving, and acceptance alone cannot reconstruct current
outputs per round. A fresh whole-model trace would be required to update those
buckets and round allocations. The newer HTTP throughput and reference-replay measurements above do not
replace those component profiles.

## Historical matrix-operation campaign, 2026-10-22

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

### Historical integrated 64K result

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
prefill-produced output gives **9.977 and 10.504 TPS**, respectively. That historical
run therefore did not requalify a strict 500-prefill/10-post-prefill-output TPS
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

## Historical whole-model profiling runs and comparison

The matrix-campaign trace uses the same binary/backend as that campaign's integrated control;
the earlier runs use the previous binary. All use official-checkpoint preparation,
MTP, automatic expert residency, 32 threads, two configured serving slots, one active request,
73,728 context capacity and 4,096-row internal prefill batches. The prompt has
65,536 independently counted tokens; none came from the prefix cache. Each cold
request generated 128 committed outputs. The continuation retained 65,663 tokens,
computed nine more and generated 64 outputs.

Expert storage retains the existing IQ2_XXS gate/up and Q2_K down compact baseline
with opportunistic native FP4 overlays; compressed KV remains F16. No diagnostic
memory allowance, host-reserve reduction or quantization change was used.

| Run | Cold prefill | Cold decode | Continued decode | Acceptance, cold / continued |
| --- | ---: | ---: | ---: | ---: |
| Earlier CPU-sampled control, no GPU tracing | 128.4106 s / 510.36 TPS | 11.80 TPS | 14.77 TPS | 0.750 / 0.976 |
| Earlier GPU/API/ROCTx trace, also CPU sampled | 142.8800 s / 458.68 TPS | 10.58 TPS | 9.89 TPS | 0.800 / 0.745 |
| Matrix-campaign integrated control, no tracing/sampling | 131.3118 s / 499.09 TPS | 10.06 TPS | 10.67 TPS | 0.580 / 0.630 |
| **Matrix-campaign GPU/API/ROCTx trace**, no CPU sampling | **147.7629 s / 443.52 TPS** | **9.91 TPS** | **12.93 TPS** | **0.691 / 0.953** |

Reported decode TPS includes the output supplied by prefill. The component
round calculations exclude that output, leaving 127 cold and 63 continued
outputs. The matrix-campaign untraced control is historical context; its traced timings
supply the component tables below. The latest overall gaps use the early-cohort normal qualification in the
assessment above; these historical component tables are unchanged.

The matrix-campaign traced prefill is **12.5% slower** than its untraced prefill.
Decode acceptance also changes: the traced continuation has much higher
acceptance and higher TPS despite instrumentation. Adaptive residency can change
the native/compact expert mix, and generated streams differ. **Do not apply a
uniform overhead correction or attribute every cross-run difference to kernels.**
The old trace also included CPU sampling; the new trace does not. These are
representative measurements, not confidence intervals.

Every case in these runs retained all 7,680 baseline groups, with zero expert demand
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

## Last whole-model prefill profile: historical component budgets

These allocations use the matrix-campaign trace. Use the current gap tables
above for the latest server; no newer whole-model component breakdown exists.

This is the **matrix-campaign** cold-prefill trace envelope, including
request setup and the final held-back token: **148.130 seconds**, versus
147.7629 seconds on the native prefill timer. GPU kernels occupy
**142.307 seconds**. Summed and union kernel time agree, so the
following buckets are additive for this capture. The previous-trace column is
historical context, not a fixed expert-version or numerical-workload A/B.

The target allocation retains the original **87.381-second** total budget for
65,536 / 750 TPS. The historical component speedup is calculated from that trace's measured
cost divided by that component's proposed allocation.

| Component | Original trace, seconds | Matrix trace, seconds | 750 TPS allocation, seconds | Speedup from matrix trace |
| --- | ---: | ---: | ---: | ---: |
| Bulk routed expert FFN, including fused work/routing | 52.873 | **56.779** | 31.000 | **1.83×** |
| Other linear dispatches: projections, shared FFN, heads and conversions | 37.899 | **38.336** | 24.000 | **1.60×** |
| Attention dispatches | 28.430 | **28.908** | 19.000 | **1.52×** |
| Indexer scoring | 3.487 | **3.479** | 2.300 | **1.51×** |
| HC mixing | 4.962 | **4.971** | 3.200 | **1.55×** |
| Other GPU work: norms, layout/copy, top-k and elementwise | 9.784 | **9.834** | 5.000 | **1.97×** |
| Outside kernel execution | 5.872 | **5.823** | 2.881 | **2.02×** |
| **Total envelope** | **143.308** | **148.130** | **87.381** | **1.70× traced** |

That traced envelope needs **60.75 seconds removed**; the matrix-campaign
untraced run needed **43.93 seconds removed**. These are historical gaps.
The latest untraced prefill gaps are **46.14 seconds** for default exact
indexing and **44.84 seconds** for experimental binary indexing. Trace overhead is not uniformly distributed across the
buckets, so the two gaps must not be conflated.

The first three GPU buckets consume
**87.2%** of kernel
time. Eliminating all outside-kernel time would save only 5.82
seconds. Large improvements must include the GPU calculations themselves.

Bulk FFN time increased by **3.906 seconds** in
this capture. In particular, kernels named `ds41_bulk_native_*` account for
**8.306 seconds versus 0.632 seconds** previously. The native gate/up and down
kernels themselves account for 7.748 seconds in the new trace. The adaptive
runtime uses the best loaded expert version, so more native FP4 work can change
both cost and numerical outputs without changing the precision policy. This is
not evidence that the new compact decode fusion slowed bulk prefill: that
fusion does not implement the bulk path. It also prevents claiming a controlled
prefill regression or improvement from the aggregate comparison alone.

Representative kernels from that historical matrix trace:

| Kernel, shortened name | Calls | Matrix-trace total seconds | Median call, ms |
| --- | ---: | ---: | ---: |
| D512 streaming attention, 2 groups / 16 waves | 32 | 0.666 | 20.560 |
| Routed fused gate/up GLU, BN128 | 340 | 22.843 | 69.568 |
| Routed down projection, BN128 | 340 | 13.921 | 42.393 |
| Native FP4 bulk gate/up | 340 | 5.125 | 10.805 |
| Native FP4 bulk down | 340 | 2.623 | 5.641 |
| Prefill indexer WMMA | 8 | 0.009 | 0.938 |

BLAS-named `Cijk` kernels total **30.434 seconds**, already included in
these buckets. Standalone dequantization kernels total 1.466 seconds;
weight decoding fused into FFN kernels is additional and not separately timed.
Neither count is an extra cost to add to the table.

## Original trace: linear work split by matrix shape and vocabulary output

This subsection retains the **original pre-change trace's** detailed shape
breakdown. Its 37.899-second / 61.837-ms totals and per-output shape costs are
historical; the matrix-campaign tables give the last measured whole-model
linear cost. Neither supplies a current linear total after binary vocabulary integration.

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
needs output distributions for generation and speculative verification. This was the motivation for the later binary vocabulary lookup, which is now
implemented and qualified on eligible greedy MTP lanes. The 15.46-ms head cost
in the 219.89-ms original round is historical; it is not a remaining current
saving or an updated head total. A new whole-model trace is needed to measure
its actual contribution after integration.

This subdivision reuses the recorded trace, without a new inference run.
It uses unique HIP correlation IDs and same-thread enclosing dispatch intervals,
clips kernel durations to the original phase boundaries, and divides decode by
its 55 rounds. The sums reproduce the original linear buckets. The reproducible
[analysis script](/home/llm-server/.cache/ds41-runs/profile-750-20/linear-shapes/analyze.py)
and [per-shape results](/home/llm-server/.cache/ds41-runs/profile-750-20/linear-shapes/results.json)
are retained with the profiling evidence. Shape thresholds are analytical labels,
not changes to runtime dispatch or new performance budgets.

## Last whole-model decode profile: historical round and output budgets

The 215.14-ms round and 101.64-ms/output figures below describe the matrix
trace, not the latest 90.01/94.99-ms default or 83.14/78.27-ms experimental
untraced output costs. Their component allocations remain historical sketches.

The historical matrix cold trace contains **60 speculative rounds** committing 127
outputs after the prefill-produced output: **2.117 outputs/round**.
The round envelope is **12.9084 seconds / 215.14 ms per round**.
The old trace committed the same 127 outputs in 55 rounds: 2.309 outputs/round
and 219.89 ms/round. Thus round time fell **2.16%**,
but outputs/round fell **8.33%**. Time per
committed output rose from 95.23 to **101.64 ms**.

At that historical traced yield, 20 TPS requires **105.83 ms/round**, or **50 ms per
committed output**. The updated allocations preserve the original relative
budget shares (36:30:17:7:11:10) and rescale their sum to the new round budget.
They are illustrative allocations, not predictions of attainable kernel speeds.

| Component | Original trace, ms/round | Matrix trace, ms/round | 20 TPS allocation at matrix-trace yield, ms/round | Speedup from matrix trace |
| --- | ---: | ---: | ---: | ---: |
| Linear work, including target and draft/head work | 61.84 | **57.90** | 34.32 | **1.69×** |
| Adaptive expert FFN | 52.07 | **46.03** | 28.60 | **1.61×** |
| Attention | 29.41 | **29.84** | 16.21 | **1.84×** |
| Indexer scoring | 12.68 | **12.75** | 6.67 | **1.91×** |
| Other GPU work, including HC/layout/elementwise | 21.86 | **22.01** | 10.49 | **2.10×** |
| Outside kernel execution | 42.03 | **46.61** | 9.53 | **4.89×** |
| **Total** | **219.89** | **215.14** | **105.83** | **2.03× traced** |

The expert FFN bucket fell **11.6% per round**,
and linear work fell **6.4%**. These
cross-run observations are consistent with component gains but do not isolate
causality: token batches, acceptance and resident versions vary. Outside-kernel
time increased from 42.03 to
**46.61 ms/round**, offsetting part of the GPU gain.
The remainder is not a pure CPU dispatch measurement; it includes gaps, transfers,
scheduling, waits and instrumentation.

For a comparison independent of the unit “round,” the same historical matrix-trace costs are:

| Component | Historical matrix-trace ms/committed output | 20 TPS allocation, ms/output |
| --- | ---: | ---: |
| Linear work, including target and draft/head work | 27.36 | 16.22 |
| Adaptive expert FFN | 21.75 | 13.51 |
| Attention | 14.10 | 7.66 |
| Indexer scoring | 6.02 | 3.15 |
| Other GPU work, including HC/layout/elementwise | 10.40 | 4.95 |
| Outside kernel execution | 22.02 | 4.50 |
| **Total** | **101.64** | **50.00** |

Combined linear plus adaptive expert FFN cost is **49.10 ms per committed
output**, versus **49.33 ms** in the old trace. Their per-round gains were
largely offset by the lower output yield. Doubling just those two buckets,
with all other work and yield fixed, would reduce total time to about
**77.09 ms/output / 12.97 TPS**, not 20 TPS. Reaching the target also requires
less attention/indexer/support/submission work or a higher net speculative yield.
This is arithmetic on the captured workload, not a prediction of a replacement
implementation.

GPU kernels alone take **168.53 ms/round**, exceeding
the 105.83-ms target. Even eliminating all outside-kernel time would reach
only about **12.56 TPS at this observed yield**. That is a
bound for this instrumented workload, not an absolute hardware limit.

The matrix-campaign trace contains **308,278 kernels / 5,138 per cold
round**, versus 5,237 per round in the old trace. The new compact gate/up kernel
is present in the trace; reduced kernel count and faster components have not
removed the much larger verification budget gap.

### Acceptance still changes the target

The matrix-campaign traced continuation has **22 rounds / 63 subsequent outputs**,
or **2.864 outputs/round**, at **224.77 ms/round**.
Its 20 TPS budget was **143.18 ms/round**; that historical traced
continuation needs 1.57× more throughput.
It had higher acceptance than that campaign's untraced continuation. These
round figures must not replace the latest untraced gaps in the assessment.
Acceptance alone does not establish the newer trials' committed outputs per round.

| Committed outputs per round | Round budget for 20 TPS |
| ---: | ---: |
| 1.5 | 75 ms |
| 2.0 | 100 ms |
| 2.117, historical matrix cold trace | 105.83 ms |
| 2.5 | 125 ms |
| 2.864, historical matrix continued trace | 143.18 ms |
| 3.0 | 150 ms |

`TPS = committed outputs per round / seconds per round`. More proposals can
increase yield but also increase verification work and lower acceptance. The
historical table therefore uses its measured yield rather than assuming the
old 111-ms allocation still delivers 20 TPS.

## Original trace: dispatch, CPU, transfers and NVMe

The detailed CPU/copy attribution in this subsection belongs to the original
profile. Matrix-campaign kernel counts and historical outside-kernel allocations are
reported in the decode section above. No new CPU samples or copy-engine attribution were
collected for this table refresh.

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

The latest overall target gaps are in the assessment above. The historical
whole-model trace still helps choose investigations; its per-round allocations
need a new trace and measured output yield before serving as current budgets.
Binary vocabulary lookup is already integrated. The binary indexer experiment
does not establish a faster scoring pipeline and remains optional.

1. **For decode, investigate resident graph replay and fewer tiny operations.**
   The launch count and disabled replay justify this before more isolated 2%
   kernel tweaks. A meaningful result would reduce outside-kernel time toward
   10–15 ms/round and also remove small GPU operations. That still needs faster
   linear, FFN and attention work to reach the historical matrix cold-trace 105.83 ms
   budget.
2. **For prefill, seek materially better FFN and projection dataflows.** A budget
   near 31 seconds FFN and 24 seconds other linear work requires much more than
   selecting a nearby launch geometry. Use actual routing distributions: existing
   4K-versus-3K screens improved some occupancies by 16–20% but regressed another.
   Prior complete compact-FFN hipBLASLt screens were 2.5–3.6× slower, and the tested
   existing dense WT2 engines also lost. Those results reject particular tested
   replacements, not every library or future kernel; there is no known drop-in
   library setting that supplies the needed gain.
3. **Treat attention/indexing as substantial work, not the sole answer.** The
   latest binary indexer pipeline took 0.460 ms versus 0.242 ms on a real
   64K-context query, while recovering 500/512 selections with a 16K shortlist.
   Its higher whole-server TPS coincided with changed acceptance and output;
   it is not a verified kernel improvement. Earlier application of existing
   candidate-block eligibility or a different retrieval algorithm are possible
   future investigations, requiring their own quality and complete-cost checks.
   The historical six-variant 4K attention sweep also found no useful gain.
4. **Use net speculative yield, not acceptance alone.** Record committed outputs,
   proposals, round count and round latency together. Longer windows or a better
   draft might relax the GPU budget. The latest trials show how strongly
   acceptance can affect observed TPS, but do not establish a quality-matched,
   repeatable gain. A stable 20 TPS floor across lower-acceptance prompts is appreciably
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

## Historical matrix-profile evidence for the component tables

The last whole-model component tables come from
`~/.cache/ds41-runs/matmul-profile-updated/`. The checked-in
[component costs, target allocations and provenance](evidence/component-budgets-updated-2026-10-22.json)
retain full precision for recomputing the displayed ratios. `summarize.py` in
that evidence directory maps the same GGML dispatch categories used by the
original table; decode “other” includes HC. No microbenchmark percentage is
subtracted from a profile measurement.

The directory contains the timestamp-bracketing probe (`sdk-clock.json`), exact
launcher (`gpu/run.py`), resolved configuration, raw CSV/Perfetto trace,
`gpu/analysis.json`, request artifacts and serving metrics. The profiler SDK
clock was verified as `CLOCK_MONOTONIC`; all analyzed CSV rows passed the
parser. Source at launch was `5e42bb3` with documentation-only working changes.
The executable and backend hashes exactly match the matrix-campaign integrated control:
`d776775db64339abdd5f8a85cdb44fc11e5a5bb69632fa48be73d24729cbda2e` and
`6d50e39f608bc12d4a180f2e070947259ab08301c1cd3797edaf3d2cd4aea3b0`.

Warmup, cold 64K and continuation completed, with all 7,680 baseline groups
available and no expert demand waits or process swap. As in the original trace,
the profiler finalized output after SIGTERM and GDB reported status 255. This
is complete trace evidence, **not a new clean-shutdown qualification**; the
untraced integrated run separately passed strict shutdown. Both the profiler
and inference process have stopped. No runtime or kernel implementation changed
for this table refresh.

## Original profile evidence, reproducibility and limits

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
