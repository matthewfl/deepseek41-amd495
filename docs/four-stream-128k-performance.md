# Four-stream 128K decode performance work

The target is **at least 40 aggregate sustained decode tokens/s across four
active conversations**, each with at least **131,072 tokens of context**, while
keeping the server configured for **401,408 tokens per stream and four request
slots**. This is in progress; component improvements are not a passing serving
result. No clock, power-mode or target-precision change is part of this work.

The starting four-by-400K qualification measured 10.264 aggregate tokens/s with
MTP off. It is not a 128K baseline. [That report](context400k-four-streams.md)
remains the capacity evidence until the changed executor is rechecked.

The [four-stream roofline analysis](four-stream-roofline.md) separates existing
weight sharing from independent KV work and assesses the remaining 40 TPS budget.

## Initial findings

The old launcher applied its fast target flags only to the two-slot strict MTP
profile. Four-stream AR therefore omitted existing direct paged indexing, mapped
history buckets, shared page maps, static norm mirrors and resident replay.
These target execution choices are independent of whether draft proposals run.
The four-stream AR profile now selects them while keeping exact indexing and the
same target quantization/vocabulary policy.

A synthetic four-independent-slot test checks identical logits and persistent
KV/compressor state against the legacy path. Shared map entries fall by half for
the fixture's two matching layers; mapped buckets reduce eight changing graph
families to two over the stable interval. The 128K exact direct-paged indexer
screen is approximately 7–9 times faster than generic mapped scoring, with
bit-identical scores. These are component observations, not whole-server gains.
See component evidence and limits (archived: `docs/four-stream-graph-screen.md`).

Replay requires both a resident-weight lease and an admitted scratch arena.
Enabling its environment flag alone does not create either. The new AR startup
plan authenticates prepared model metadata and sizes complete prefill/verifier
kernel scratch; it keeps the existing 16 GiB execution allowance and full
400K/four-stream geometry. Sparse execution-owner log snapshots record actual
captures, replays, guarded fallbacks and pool availability. A synthetic registry
without real resident weights must refuse replay rather than invent ownership.

The FFN investigation tests existing alternatives first. It uses random model-free
payloads and alternating HIP-event measurements with correctness comparisons,
so failed kernel ideas do not require loading a model or recomputing long prompts.
No FFN production kernel is changed merely because a microbenchmark exists.

## Measurement and iteration

Four fixed, different topics (systems, code review, lake ecology and library
planning) are repeated and sized with the serving tokenizer. Each stream carries
its own marker. A cold batch populates four independent caches; short continued
requests then make all four decode simultaneously. Request IDs, complete output
budgets, cached/fresh accounting, four-active decode samples, native batch width,
resident replay, expert-load waits and swap are checked together.

The maintained client supports `--workload diverse`. Its aggregate decode metric
uses one monotonic-clock window from earliest first output to latest finish:
`sum(output_tokens - 1) / shared_window_seconds`. Overlapping native decode
intervals must not be summed as sequential execution. Per-stream rates are also
reported; incomplete or EOS-shortened samples cannot qualify the full requested
output budget.

Without speculation, four output tokens per round require **100 ms or less per
round** to reach 40 aggregate tokens/s. FFN, projections, indexing/attention,
Engram reads, uploads, graph work and dispatch all share that budget. Synthetic
kernel estimates are used to reject implausible directions; actual HTTP output
is the completion gate. With speculation, the budget must use actual committed
outputs per verification round, not the number of proposals.

The first serving trial uses the exact four-stream AR target fast paths. If it
misses the goal, a profile of that run determines the next change. Speculation
would need batched target verification and enough physically admitted memory;
the existing per-session serial MTP loop is not four-stream batching. No reduced
context limit, fewer active streams, lower target precision, disabled adaptation,
or fabricated cache is accepted as a substitute for the requested result.

## First full-model result: target not met

The exact target-path changes and admitted replay ran successfully with capacity
still 401,408 and four slots. Four different 131,072-token prompts each completed
128 outputs. A synchronized replay of those same prompts then restored 131,071
cached tokens and computed one fresh token per stream, returning 256 outputs each.
Its result was **23.034 aggregate sustained tokens/s**, about **5.76 per stream**.
There were 255 native four-row rounds and 44 sampled four-active decode states.
The required gain is still **1.737 times**; this does not achieve 40 tokens/s.
Compact measurement receipt (archived: `docs/evidence/four-stream-128k/first-ar.json`).

| Current synchronized four-row round | Mean time |
| --- | ---: |
| GPU graph execution | 163.27 ms |
| Input/Engram setup | 7.52 ms |
| Graph preparation | 2.36 ms |
| Readback | 0.11 ms |
| Shared output-window equivalent | 173.66 ms |
| Required at 40 aggregate tokens/s | 100 ms |

Engram wait is inside setup, not an additional row to add to the total. Timings
come from native round instrumentation. The separate diagnostic below divides
GPU work into kernel families. A practical
first budget is roughly 88 ms GPU work plus 12 ms host/I/O, requiring a substantial
GPU reduction rather than another small dispatch improvement.

The real conversation continuation also passed, at 18.065 aggregate tokens/s over
the whole shared window. Three streams restored 131,199 tokens and computed 25 fresh
tokens; the fourth restored the older131,071-token checkpoint and computed 157.
It joined decode later. This is a valid serving observation but includes staggered
suffix processing, so the synchronized replay above isolates four-ready-stream
throughput. No incomplete or short response was omitted from either cohort.

No replay fallback, expert demand wait or process swap was recorded. Actual
captures/replays and direct-paged dispatch increased. The isolated FFN alternatives
were slower, with the current path near its payload bandwidth floor; those
microbenchmarks are documented separately (archived: `docs/evidence/four-stream-ffn-2026-11-04/README.md`)
and are not substituted for a component attribution of this serving run.

The installed SDK lacked its attach helper. A temporary local overlay supplied
the matching [official 7.14 helper](https://github.com/ROCm/rocm-systems/blob/therock-7.14/projects/rocprofiler-sdk/source/bin/rocprof-attach.py),
but attachment then explicitly refused because this server was not started with
attachment support enabled. No live SDK injection succeeded. Temporary per-process
ptrace permission was restored; global ptrace policy was never changed. A bounded
synthetic-history diagnostic has now completed with actual model weights and
four independent paged histories seeded at 131,072 positions. It avoids repeating
four long prompt prefills. Eight warmup and sixteen measured rounds produced
71,168 kernel records. SDK instrumentation deliberately selected eager execution
(`host_diagnostic_capture`), so this is kernel attribution, not resident-replay
or HTTP throughput qualification.

| Diagnostic kernel family | Summed device duration per four-row round |
| --- | ---: |
| Expert compact gate/up | 27.97 ms |
| Expert Q2 down | 23.57 ms |
| Other routed expert kernels | 9.36 ms |
| MXFP8 dense projections, four-column variant | 39.26 ms |
| Streaming attention | 22.02 ms |
| Attention indexed-row preparation | 7.39 ms |
| Direct paged indexer scoring | 5.84 ms |

These are sums of kernel durations, not independently additive critical-path
measurements of the HTTP run. Zero-valued history and synthetic token routing
also differ from real conversations. The instrumented mean was 201.38 ms wall
and 184.11 ms compute; it must not replace the uninstrumented 23.03 tokens/s
baseline. The trace establishes substantial costs worth investigating in dense
MXFP8 multiplication and independently addressed batched attention. Existing
MXFP8 kernels already reuse a loaded weight block across four input columns;
a presumed fourfold duplicate weight read is not an established defect.

Current experiments use small correctness-checked kernel fixtures before another
full model load. The previous ten-minute benchmark cap is lifted for this work;
long runs are allowed when necessary, with bounded tests used to reject poor
ideas promptly. Diagnostic details (archived: `docs/four-stream-graph-screen.md`).

## Integration checkpoint: component work, not a new serving result

Independent-slot q4 attention is now selected by default for the existing
qualified five-split/one-head-group schedule. The actual graph and HIP replay
fixtures pass in the main worktree: distinct nonuniform histories, exact output
and persistent state, ineligible fallback, and dynamic-input replay. The two GPU
checks take about 1.6 seconds together. This establishes integration correctness;
the next full HTTP measurement must establish its whole-model gain.

The speculative cohort work is deliberately separate from ordinary five-row
execution. These pieces are implemented and tested:

- Request-owned proposal preparation and later consumption of injected target
  results. Two simultaneous proposals survive shared draft scratch reuse with
  exact serial-reference outputs, KV, features and learning observations.
- Four independent reservation/rollback owners, deferred output publication,
  mixed accepted prefixes, cancellation and slot-generation protection.
- Exact cumulative-journal merging for independent retained prefixes: 1024 CPU
  cases, plus actual HIP registry begin/merge/commit/cancel tests. Legacy
  five-row staging is unchanged. Graph completion authenticates the same
  transaction and manifest and is recorded only once.
- A separately tagged twelve-row FFN operator with correctly sized scratch,
  exact route GEMV arithmetic and all twelve journal images. Actual operator
  tests compare numerical outputs and journal bytes with independent references.

The typed cohort graph and production engine integration are now implemented.
A small four-stream engine test passes in 1.82 seconds, covering mixed proposal
widths, q1 replacement authority, accepted/rejected drafts, unequal stream drain,
fallback outside the admitted history interval, and reuse of the same pinned
buffer bank after an idle interval. The existing serial-engine regression also
passes (4.84 seconds). The integrated test found and fixed a journal-image
alignment defect: external HIP buffer bases require 128-byte alignment.

**Full-model joint speculative serving is still unverified.** Startup admission
is being completed for the optimized steady-history band from 131,072 through
139,264 tokens; the existing AR path preserves the full configured 401,408-token
capacity outside that band. The complete metadata sweep covers 3,108 batch/map
families. The loader and materialized-workspace readmission now derive and publish this
proof, with a 512-row prefill limit. The phase-only execution floor measured
at v4 startup is 7,011,115,008 bytes, including a 364,777,472-byte kernel pool;
total mandatory workspace is 12,646,809,600 bytes, with draft weights separate.
The current optional HILO allocation union conservatively adds 413,696 bytes,
so its derived floor is 7,011,528,704, pool 365,191,168 and total workspace
12,647,223,296 bytes. Its three integrated CPU gates pass; a fresh physical
readmission is still required for the next process.
The production proof is recomputed at startup and readmission. Full-model
allocation, baseline residency and real HTTP throughput still require a serving
trial; an environment flag cannot substitute for that evidence.

Several alternatives have been rejected promptly in bounded tests. MXFP8
reduction/row scheduling and grouped scalar expert kernels did not help. A naive
twelve-column MXFP8 kernel also loses on the large projections; its exact
diagnostic and results (archived: `docs/evidence/mxfp8-cohort-2026-11-04/README.md`) remain available.
Wider batching therefore needs a measured projection strategy as well as correct
transactions. No component timing or speculative maximum output count is being
reported as achieved serving TPS. The latest verified four-stream result remains
**23.034 aggregate tokens/s**.


### First joint-server startup: rejected before a decode result

The joint server completed both allocation proofs, but physical admission under
that host load held only 140.434 GiB of the 142.383 GiB compact expert baseline.
Actual readiness reported missing expert groups and demand-load waits. This
attempt is rejected as a throughput result; no decode TPS is claimed. GDB itself
held approximately 1.41 GiB of shared-library symbols. The retry uses the same
same executable with shared symbols deferred until a failure, and
requires full expert residency plus successful physical readmission before
starting the long prompts. The host guard remains 8 GiB. See the
startup receipt (archived: `docs/evidence/four-stream-128k/cohort-v1-startup.json`).

Cancelling the benchmark parent did not cancel its already-spawned client. That
client was explicitly terminated; the native server was then stopped because
its in-progress prefill continued after the HTTP client disconnected. Future
benchmark cancellation must verify that native work has actually stopped.

The lighter-debugger retry also failed initial full-residency admission
(142.212 GiB available expert budget versus 142.383 GiB required), so it was
stopped before weight upload or long prefill. Workspace phase handoff is being
implemented rather than repeating host-memory-sensitive launches.

The snapshot harness also had a library-copy defect (`ldd` uses `=>`, while
the script checked `->`). Only the executable was copied. The two aborted
attempts therefore do not establish immutable-library provenance. The next
launch must copy and hash every resolved project library, then verify the
loader resolves them inside the snapshot before starting the process.


### Exclusive workspace phases and rejected kernel candidates

The four-slot joint profile now releases its complete gathered runtime before
bulk prefill and releases the prefill runtime before decoding resumes. Canonical
paged KV, retained features, pending tokens and sampler state remain live.
Existing decoders yield while a bulk prompt finishes; this increases their
latency when a new large prompt arrives. The target measurement uses four
already-prefilled streams. A 4.68-second actual engine fixture verifies owner
retirement and exact deferred KV/features/RNG, followed by the same final
outputs and learning observations as serial execution. Existing serial/cohort/
mixed-sampling regressions also pass. This removes 4,191,576,064 bytes of proven
mutually exclusive native workspace; all prefill host/metadata charges and the
8 GiB host reserve remain accounted.

The packing-based grouped-attention prototype is retained on experimental
commit `93cd222` rather than enabled in production. Its captured, packing-
inclusive two-layer 128K pipeline takes 1.631 ms against 1.108 ms for the
existing path, despite correctness passing. See the
attention rejection (archived: `docs/evidence/four-stream-graph/cohort-depth-attention.md`).
The existing integer-MMQ16 FFN also regresses on realistic four-stream expert
reuse: 6.196 ms against 4.244 ms. See the
FFN rejection (archived: `docs/evidence/triple-expert-mmq16-2026-11-04/README.md`).
The optional HILO projection implementation is off pending its allocation and
model-quality gates. No new end-to-end throughput is established by these tests.


### Corrected cohort replay and current full-server measurement

Source `0848f61` fixes a remaining legacy five-row eligibility ceiling in the
resident graph replay scope. Only validated, admitted typed cohort graphs may
use eight or twelve rows; ordinary untyped graphs retain the legacy limit.
Actual owned adaptive-FFN fixtures capture once and replay four times at both
row counts, with no fallback and exact output/journal agreement. Separate
integrated numerical and replay tests pass in 1.87 seconds. These tests do not
prove whole-model replay residency or serving throughput.

`cohort-target-v3` was deliberately stopped before long prefill when this
eligibility defect was identified. `cohort-target-v4` uses source `9884627`,
a verified executable plus four project-library snapshots, and deferred GDB
shared symbols. It is configured for 401,408 tokens and four slots. Its driver
requires full expert-baseline readiness and physical full-baseline admission
before four diverse 131,072-token prompts, followed by a synchronized
256-output-token replay measurement. The run was intentionally stopped during expert loading, before prefill; the latest valid
full-serving result remains 23.034 aggregate TPS, not the 40 TPS target.


The v4 first physical admission now passes: full_payload=resident_limit=142.383
GiB and partial=0, after all 3,108 families. This establishes initial fit, not
materialized readiness. A subsequent CPU construction with actual 40-layer
descriptors exposed another replay gate: typed q8 graphs have 12,676 nodes and
q12 graphs 19,119–19,491, whereas the backend rejects more than 8,192 ggml
nodes. Therefore v4 was stopped before long prompts; it is not a throughput
result. The correction must distinguish ggml topology limits from captured
HIP node limits and preserve aggregate memory/admission bounds. Larger-graph
replay coverage is required before the next full launch.


The replay-size correction is integrated as `e15b43f`. Topology metadata is
bounded at 32,768 nodes independently of the unchanged aggregate 32,768
captured HIP-node limit. Signature storage remains capped at 8 MiB and opaque
driver admission at 256 MiB. Actual q12 metadata has a conservative signature
upper bound of 4,553,725 bytes. Three integrated GPU regressions pass in
2.64 seconds, including exact writable outputs/journals above the old limit
and single-execution fallback at 32,769 nodes. Each replay-qualified startup
family now checks this topology prerequisite. See the
replay-bound evidence (archived: `docs/evidence/four-stream-graph/cohort-eager-bound.md`).
This is not evidence of full-model captured HIP-node counts or throughput.


`cohort-target-v5` is the next full-serving experiment, source `5fda5db`,
with both replay eligibility corrections and explicit
`--ds41-cohort-hilo experimental_q12_hilo`. Native remains the project default.
All 27 Python configuration tests and five integrated CPU policy/parser/receipt/
allocation tests pass. The candidate still needs full-model quality evaluation;
its startup and metrics label it experimental/unvalidated. The run freezes the
executable and four project libraries, checks initial and materialized full
baseline readiness, and replays the saved cold prompts for synchronized decode.
The benchmark now separately reports actual overlap of all decode intervals;
the driver refuses target qualification without overlap and four active decoders.
No new TPS or full-model quality result is claimed while this run is starting.


V5 reached materialized readiness with all 7,680 compact expert groups resident,
zero demand waits, and experimental HILO admitted with 122 canonical receipts.
However, all four first prefill chunks failed: the bank denied a 149,426,176-byte
graph allocation at 12,508,258,304 used, then a 365,191,168-byte kernel arena at
12,624,130,048 used, against capacity 12,647,223,296. This is a workspace-accounting
failure, not a valid throughput measurement. The native process was intentionally
stopped after preserving metrics and logs.

The producer mismatch is index-selection storage: the real prefill cache allocates
for the complete context while the metadata envelope accounts for only the
maximum chunk. A correction must account for the real persistent owner or prove
and enforce a bounded replacement lifetime; existing capacity/guard and complete
expert residency must be retained. No runtime capacity reduction is accepted.


V6 uses `57851b0`: only the adaptive stager now requests selection storage for
its admitted band, with runtime checks on every slice. Legacy whole-context
callers are unchanged. Actual buffer-size metadata confirms 4,005,560,320 bytes
avoided, matching the previously missing allocation. Integrated allocation,
cohort engine and strengthened 64-row multi-band phase tests pass in 6.38
seconds; the phase fixture exercises shared-index source/follower layers and
compares serial output/cache/features. The next full-server run retains
401,408-token capacity, four slots and the same explicit experimental HILO
policy. Its executable and four libraries are frozen and live-loader verified.
It is starting; no new valid TPS result is claimed.


V6 has now passed materialized readmission and started the four real 131,072-
token requests. Live metrics verify four active prefills, all 7,680 compact
expert groups present, zero demand-load waits and zero process swap. The
512-row layer-major graph and scratch allocations passed the point that failed
in V5. This validates the corrected stager owner in the real model; it does
not yet establish completed contexts, captured decode replay, TPS or quality.
Evidence is saved under `cohort-target-v6/prefill-live-metrics.json` in the
benchmark artifact directory. The long prefill remains in progress.


### Remaining batching boundary to measure

Target verification is joint across streams, but draft preparation is still
serial: `decode_cohort_mtp` calls each session's `prepare`, which executes its
own `draft_forward` before proceeding to the next stream. Per-session projected
context windows are already incremental; the issue is repeated forwards, not
accidental recomputation of a full 128k history. Actual savings are unmeasured.

A correct four-stream B2 draft batch would stage inputs, use eight columns for
shared projections/FFN, and preserve four independent two-query attention
groups with their own context windows, positions and masks. The scalar
five-token guard must not simply be widened: concatenating eight tokens into
one bidirectional attention block would mix requests. Proposal selection,
confidence, adaptive width and RNG remain session-local. The complete q8
arena/kernel allocation and output equivalence must be qualified before
enabling this path. No new immutable weights are necessary, but the existing
scalar draft workspace bound does not prove the batched allocation.

This is a follow-up candidate only if the completed run's target-versus-total
round timing identifies worthwhile draft overhead. It is not implemented or
part of V6. The fixed-three-column FFN prototype is likewise private and only
compiled, awaiting the exclusive GPU window; no speedup is claimed.


## V6: real speculative result and failed cached replay

All four real 131,072-token prompts completed prefill and generated their full
64-token cold output budgets. Shared-clock aggregate decode measured
**14.8001 tokens/s**, below the valid 23.034 AR baseline and 40 TPS target.
The subsequent 256-token cached replay failed all four requests with
`engine_step_failed: std::bad_alloc`; it is not a throughput result. Capacity
remained 401,408 and slots four. No missing expert groups, demand-load waits or
process swap were recorded. The native server was retained for inspection, then intentionally stopped
to release the GPU for bounded regression tests. No completion notification
has been sent.

| Four-active native rounds (29 samples) | Measured mean |
|---|---:|
| Emitted tokens per round | 8.207 |
| Whole cohort round | 554.06 ms |
| Target graph dispatch and completion | 429.70 ms |
| Target graph preparation | 18.69 ms |
| Target input/Engram setup | 40.24 ms |
| Engram wait, included in setup | 36.60 ms |
| Target readback | 0.19 ms |
| Whole round minus target-step telemetry | 65.23 ms |
| Round budget at 40 TPS, same emission rate | 205.17 ms |

The dispatch/completion interval includes eager host submission and is not a
sum of independently measured GPU kernel durations. Residual time includes
drafting and transaction/acceptance work; it is not solely draft time.
Telemetry is paired to the immediately following four-stream round, excluding
draining rounds. Proposed draft acceptance was 122/181. Acceptance alone cannot
bridge the 2.70x whole-round gap.

Compiled replay was not functioning: the sampled backend counters report one
capture, zero replays, 24 fallbacks and `signature_admission`. The pinned
16 MiB metadata pool denied contiguous signature allocations despite remaining
aggregate space. Optional derived graph retention also consumed mandatory bank
slack: the replay denied a planned 7,864,320-byte writable feature window at
12,645,031,936 used against 12,647,223,296 capacity. Audits found no stale
permanent session/window leak. Derived graph reclaim must precede future
mandatory allocations, and replay signatures need explicitly bounded,
provider-accounted contiguous storage. Increasing clocks or reducing context,
slots or expert residency is not the fix.

Artifacts: `cohort-target-v6/cold/summary.json`,
`cold-native-round-analysis.json`, `replayed/summary.json` and
`after-replay-failure-metrics.json` under the benchmark directory.


### Corrections and component candidates after V6

The replay ownership correction now separates bounded signature payload from
fragmented control metadata: an explicit 8 MiB provider-backed slab serves the
six signature entries, retaining the existing total signature and captured-node
limits. Startup accounts this once as a fixed owner, including AR/diagnostic
profiles. The current derived execution floor remains 7,011,528,704 bytes;
fixed workspace becomes 5,644,083,200 and total capacity 12,655,611,904 bytes.
Optional derived caches have a 31,457,280-byte feature watermark and are
reclaimed at mandatory restore/capture/window boundaries. The watermark is
not a second reservation: actual-fit fallback handles mandatory-only owners.
CPU resource, provider, startup and paged-MTP memory tests pass. The decisive
GPU graph-churn/four-restore regression is still pending; no serving fix is
claimed from these CPU tests.

Experimental HILO now supports typed widths 8–12 without increasing its
393,216-byte scratch maximum. Twenty real-weight role/width cases pass against
native and sampled FP64 references (NMSE at most 8.03e-12). Captured q9–12
component gains range from 1.11x to 1.61x; q8 shared-down and Engram retain
native execution because they regress. Integrated admission/receipt/allocation
tests pass in 0.11 seconds. These are component results, not serving TPS. See
the full width evidence (archived: `docs/evidence/four-stream-graph/hilo-widths-8-12.json`).

### Integrated verification before v7 (2026-11-04)

The main build at `1070167` passed the maintained cache-pressure, resident-replay,
and wide-topology replay GPU tests in 6.27 seconds. The pressure test checks
eight checkpoint owners and four exact simultaneous restores; its synthetic
drafter runs without the admitted pool arena. The separate owned replay tests
exercise capture/replay and signature limits. These are complementary checks,
not proof of combined full-model serving replay. Four CPU scratch/accounting
checks also passed in 0.13 seconds.

The maintained grouped-FFN runner against the main libraries passed actual
operator bitwise q1/split comparisons, all-N journals, two replays, malformed
scratch rejection and guards at widths 8–12. Its whole-pipeline compact speedups
were 1.241/1.330/1.319/1.428/1.463× at widths 8/9/10/11/12; mixed-width cases
were 1.190–1.348×, partially reusable routes 1.114×, native-only 0.996×.
These remain component measurements, not end-to-end TPS claims.

A v7 executable and four loader-verified project libraries were frozen under
`cohort-target-v7/runtime`, with 401,408 context capacity and four slots.
The initial preparation receipt explicitly records that the server has not
yet started; launch and benchmark artifacts determine its eventual outcome.

### Private staged-drafter CPU checkpoint

Private commit `b8ba5ea` (on prototype `8570ebe`, not merged or admitted)
passes the actual session staging APIs against an inline fixed-transformer
producer. Root independently reran `run_dspark_staged_cpu.py` with the current
main build: native B2 greedy, native B2 sampled and checkpoint-five/effective-B2
greedy cases all pass. Four requests across four rounds cover q2/q3 width
decisions, rejection, feature/commit history, permutation, cancellation and
RNG equality; sampled coverage confirms actual RNG advancement. Transformer
and target numerical outputs are injected, and journal callbacks are not
physical GPU journals. This establishes CPU transaction behavior only.
Batched GPU numerics still require retesting after the isolated stream-order
and native-column-dispatch corrections; no batched drafter is active in V7.
