# Next preparation architecture: no supported large fusion candidate yet

Source/profile audit only. No implementation, build, GPU run or new algorithm.
The just-completed Q_B/GU overlap experiment is closed; it is not reopened here.

## Decision

**No presently evidenced, untested preparation transformation justifies a new
large engine rewrite.** This is a statement about the retained evidence, not a
proof that preparation cannot improve. The next useful step is a small current
subphase measurement, using existing instrumentation, before choosing a new
kernel or owner boundary. Another projection-packing, producer-ring, independent
stream, or inverse-RoPE fusion control would repeat a closed experiment.

The latest lightweight run has 494.064s member preparation, 386.477s packed FFN
and 914.457s total. Reaching 524.288s requires 390.169s less wall. Improving only
preparation would require it to fall to 103.895s: **4.755×**. Preparation is a
container for many GPU operations, not 494s of CPU setup or one removable copy.

## Source path and real numerical boundaries

Current source anchors in `runtime/src/deepseek4/deepseek4_graph.cpp`:

- `build_mla_qkv_projection`, line2478: Q_A -> weighted RMS -> Q_B, plus a
  separate KV projection -> weighted RMS. The Q_A and KV inputs have different
  consumers and dimensions; concatenating weights does not remove useful dots.
- `build_mla_qkv_rope`, line2520: model-required RoPE boundaries.
- `build_mla_output_projection`, line2540: eight distinct output-A groups,
  then output-B. The BF16-rounded intermediate cannot be removed by composing
  weight matrices while claiming identical precision semantics.
- `ds4_define_prefill_hc_pre`, line8276: true-F32 HC input norm/coefficient
  projection/split, plus collapsed working input.
- Member path near14518–14619,15167,15209–15247,15307–15408: HC attention
  prelude, attention graph compute, attention HC postlude and FFN prelude.
  The wrapper `deepseek4_prepare_adaptive_prefill_layer`, line15917, therefore
  covers several dependency-separated operations rather than one dense kernel.

The current MXFP8 large-GEMM adapter uses BF16 weights/activations, F32
accumulation, BF16 GEMM results, and F32 graph storage. Fusion may preserve a
rounding boundary inside a producer, but moving/removing that rounding is a
numerical change that needs a declared reference and quality screen. Numerical
reassociation is not categorically forbidden; earlier vendor controls already
accepted same-precision non-bitexact reductions and still lost on time.

## Evidence already closes the obvious candidates

| Candidate | Retained evidence and limitation |
|---|---|
| Bigger Q_B/output-B batches | `dense-projection-packing-bound` and `current-four-member-projection-packing`: N2048→8192 Q_B essentially flat, output-B about6%; dots unchanged. |
| Faster ordinary dense library | `latest-dense-role-census`, `ck-wmma-dense`: all87,647 dense dispatches accounted; main roles already16–21 usefulTF/s; earlier exact-shape CK/library controls did not establish2×. |
| Batched output-A + strided conversion | Existing `grouped-mxfp8-batched-2026-11-04` positive local control and integrated `output-a-strided-convert`; not new. Larger scratch and local timing cannot be transferred to the whole stage. |
| Persistent dense BF16 weights | `dense-constant-rematerialization`: entire repeated MXFP8 decode class17.646s in old trace; all-layer shadow13.67GB plus admission/lifetime cost. |
| Fused HCpost/collapse/RMS | `hc-f32-pipeline-audit`, `hc-boundary-control`, `hc-same-call-stager`, `hc-norm-isa-audit`: complete control already exists; modest~14s conditional saving, actual-stager numerical discrepancy unresolved. Not a fresh large lead. |
| True-F32 HC library | `hc-f32-lt-integration`: actual complete-operation~1.033× with overlapping windows, not library-only1.49×. |
| Attention inverse-RoPE epilogue | `ds41-fused64-epilogue`: numerically qualified but primary2048 operator did not improve. |
| Attention QK/PV staging or another CTA geometry | Existing operand-pipeline, sixteen-head CTA and fused64 controls have specific resource/traffic limits; no new large deletion identified. |
| Exact candidate-only reader indexer | `exact-attention-indexer-reuse-source-gate`: current causal plan leaves reader rectangle only5.14% of indexer dots; hypothetical deletion~0.18% old wall under equal-service illustration. |
| Independent Q_B/GU streams | `qb-selector-gu-coexec`: sustained1.017× pair; actual trace proves overlapping execution and expanding kernel durations. Not a dispatch gap. |

## Traffic-only bounds do not identify a large next mechanism

In the **older traced**1054.520s population, all conversions total63.345s,
all copy/fill29.043s, and all normalization26.235s. Even deleting all three
classes completely would save only118.623s/11.25% of that run. This is an
intentionally impossible upper accounting envelope: many writes and rounding
operations are required, and unrelated callers are included. It does not imply
these classes can be fused away. Adding the whole39.490s HC class plus34.888s
HC coefficient GEMM would still be only193.001s/18.30%, and would additionally
pretend model-required arithmetic has zero cost.

A fusion might also improve its surviving GEMM, so these are **not universal
upper bounds on every possible fused architecture**. However, no retained
wait/ISA evidence currently supplies such a large additional improvement.
Source-request bytes are not external DDR bytes. The low observed application
bandwidth and the Q_B/GU interference do not alone select cache, LDS, matrix
issue, or DDR as the limiting resource.

The old traced component seconds must not be rescaled onto the current
494.064s preparation measurement. They are separate binaries/instrumentation,
cache/adaptive histories and clock populations.

## Smallest missing measurement

Before another prototype, recover or aggregate the **current untraced member
prepare subphases** on the same prompts/binary, using existing synchronized
boundaries and `DeepSeek4StepTelemetry` counters rather than per-kernel SDK
workers. Fields already exist in `deepseek4_internal.h:96–104`; the member path
already updates HCpre build/input/compute, attention build/compute/read,
attention HCpost and FFNpre wall counters at the anchors above. First establish
whether the maintained stager actually passes/aggregates those counters; zero
or missing fields are unavailable evidence, not zero cost.

Needed result: mutually exclusive prepare attribution or explicitly nested
parent/child spans, by full2048 versus causal-suffix calls, closing to the
494s-equivalent same-run prepare total. That could identify a current growing
subphase or hidden serialization absent from the old trace. Do not sum nested
HCpre counters or infer per-kernel times from asynchronous enqueue spans.

If one residual class then dominates, the next **short** diagnostic should
capture one actual representative operation with its producer/consumer and
logical byte/FLOP census, retaining numerical and ownership boundaries. Until
that evidence exposes a distinct deletion/reuse mechanism, this audit recommends
no new preparation implementation or broad tuning sweep.

## Minimal telemetry wiring (source edit, not yet compiled/run)

The actual cohort omitted the optional telemetry argument at stager.cpp588;
the serial/KV-only fallback omitted it too. Thus completed macro logs cannot
recover the subphase counters. The prepare wrapper already forwards a supplied
pointer through the exact same engine path; there is no need to instrument GPU
kernels or add a synchronization. `ggml-backend.cpp:481–485` shows that its
existing graph-compute calls already synchronize. The boundary also already
fences before publication.

The source edit passes an optional per-call telemetry record from the cohort
through private step_impl and both existing engine calls. It is created only
when the existing LUCE_DS4_TIMING switch is active. Cumulative fixed-size
cohort counters are reset at begin and survive member retirement, then emit
three bounded lines beside the existing final wall log. They separate normal
execution, KV-only execution, and calls with no completed engine graph. The
actual KV-only decision is observed where calculated, not recomputed by a
second policy implementation. Calls, rows, full/clipped calls, failed calls and
outer wall are recorded even when engine total is zero. A partial/cancelled
cohort retains the existing explicit status; it is not labelled complete.
The increased fixed control size is already included by control_payload_bytes
through sizeof(Impl); no GPU/pinned payload or new data-dependent owner exists.

Reported top-level engine wall fields are HCpre-attention, attention graph
build, **attention graph compute including projections/indexer/KV/attention and
conversions**, attention read, HCpost-attention, and HCpre-FFN. Their sum is
compared with engine total; the remaining wall is explicitly unclassified.
An invalid sum is flagged, not clamped into a claimed closing measurement.
HCpre build/input/compute are separately labelled *nested* and are never added
to the top-level sum. Engram counters are diagnostics, also excluded from that
closure sum. Outer wall additionally includes stager work, current retirement
and fences; it is not kernel-service time or a guaranteed exact subset of the
engine counters. Full and clipped call counts are supplied, not invented
per-shape timings. Dedicated shape timing can follow only if required.

The minimal qualification is compile the CPU stager translation unit/server
under the shared build lock, then run the existing bounded cohort/stager
fixture with timing enabled and disabled. Verify numerical/owner behavior
unchanged; summary appears only with timing enabled; normal/KV-only/no-graph
calls sum to the existing Prepare call count; outer group spans approximately
close to the existing macro Prepare span (timer/ROCTX boundaries differ
slightly); cancelled/failed status is preserved. No full128K run is authorized
by this source change. Once qualified, a single maintained bounded cohort run
can establish whether graph-compute or another subphase is the actual large
preparation target without per-kernel profiler workers.
