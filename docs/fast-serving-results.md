# Shared full and compact serving profiles — 13 November 2026

The normal `ds41-server` user service now exposes `ds41`, `ds41-fast-1bit` and
`ds41-fast-2bit` on port 8142. The profiles are implemented and passed the
functional checks below. **This qualification did not demonstrate a material
throughput improvement over `ds41`.** The names identify expert-selection
policies, not measured speed guarantees or whole-model storage precision.

## What each request does

| Model | Routed experts | Promotion and calibration evidence |
| --- | --- | --- |
| `ds41` | Best ready full-model version, including native FP4 overlays | Updates the existing full-model evidence |
| `ds41-fast-1bit` | Ready IQ1_S; otherwise resident IQ2/Q2 fallback | Separate compact demand; excluded from full-model evidence |
| `ds41-fast-2bit` | Existing resident IQ2_XXS gate/up and Q2_K down | Excluded from full-model evidence |

IQ1_S is 1.5625 bits/weight, IQ2_XXS is 2.0625, and Q2_K is 2.625 including
block metadata. The existing formats and kernels are reused. Attention, KV,
activations, vocabulary lookup, the draft model and speculative acceptance
retain their existing settings. This change does not claim a new quantization
algorithm or a larger speculative proposal window.

One process owns the weights and memory policy. Per-request profiles select
leased descriptor banks; they do not globally switch another request's
precision. Identical selected payloads can share an expert group. Ready IQ1
payloads are prepared asynchronously from authenticated native expert sources.
Until then, inference uses its resident fallback without waiting for that
preparation. RAM and disk prefix caches are separated by profile, while each
profile reuses its own continuations.

## Measured throughput

These are short functional benchmark cases with about 4K input tokens and
111–116 output tokens, not the earlier 64K/128K performance suites. They used
the normal local four-slot, image-enabled, MTP-enabled configuration with
460,800 maximum context, chunk 2,048 and strict speculative acceptance. Power
mode was unchanged. All initial summaries had **zero restored prefix tokens**.

| Request | Fresh input tokens | Prefill ms | Prefill tokens/s | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| `ds41` | 4,069 | 14,523.2 | 280.17 | 20.3 |
| `ds41-fast-1bit`, initially cold IQ1 cache | 4,069 | 14,679.0 | 277.20 | 20.4 |
| `ds41-fast-2bit` | 4,069 | 14,681.6 | 277.15 | 19.9 |
| `ds41-fast-1bit`, 28 IQ1 versions ready before request | 4,072 | 15,015.7 | 271.18 | 20.5 |

The last row uses a different document identifier to force fresh prefill. It
is a warm expert-cache check, not a repeated statistical comparison against the
first row. Background compact preparation continued during fast requests.
Decode rates use the server's decode interval; they do not include prefill.

The original full-model baseline already uses IQ2/Q2 for most experts, so Fast2
usually selects the same numerical representation while avoiding native
promotions. Fast1 had only 28 of the model's 15,360 routed experts resident in
IQ1 at the start of the warm check. Most experts therefore still used IQ2/Q2.
Resident expert count is not routed traffic coverage; this run did not measure
the fraction of expert invocations that actually selected IQ1. It would be
incorrect to describe these results as an entirely one-bit model benchmark.

Three simultaneous cross-profile continuations completed successfully. Each
reported about 6.5 decode tokens/s while sharing the GPU; the profiles did not
provide three independent single-request rates. Sequential continuations
restored 4,179–4,181 tokens and processed a 26-token suffix. Such small suffixes
took about two seconds; this work does not resolve that existing fixed overhead.

## Quality and protocol checks

All four summaries passed five recorded fact checks each: registration count,
borrower count, loan duration, unspent budget and review date. Manual review
also confirmed the opening hours, pilot dates, device count and spending
figures. This is a basic summarization screen, not a general quality evaluation
or agreement measurement against the unquantized checkpoint.

All three aliases passed streamed text, visible streamed reasoning, automatic
function calls with parsed arguments, and tool-result continuations: 12 protocol
requests in total. Their arithmetic answers were correct. Both the mixed-profile
and warm-Fast1 suites completed their cached and concurrent continuations.
Forced schema/tool constraints remain unsupported by existing adaptive bulk
admission; the screen uses the automatic tool mode used by coding clients.

At the final captured idle sample, the worker had prepared and published 67 IQ1
versions, retaining 463,241,216 bytes, with no eviction, failure, dropped hint or
remaining queued/ready work. It recorded 25 capacity deferrals; these yielded to
resident fallback and were not expert disk waits. Baseline expert demand waits
and process swap were both zero throughout the recorded suites.

## Scheduling and memory regressions

The small GPU worker fixture covers blocked source I/O without blocking owner
ticks, exact ggml codec bytes, independent full/compact banks, fallback retention,
pressure cancellation and lease-safe physical retirement. Its reserve-only case
begins with a native-filled cache and checks that replacement never exceeds the
episode's entry footprint. It retains three IQ1 versions together, verifies that
unnecessary native victims survive, and forces READY publication to coexist with
a later capacity retry. The worker and native mixed-profile engine regressions
passed together in 11.49 seconds.

Real qualification uncovered and corrected four related issues: native overlays
could prevent first IQ1 preparation; reserve-only pauses rejected safe bounded
replacement; stale capacity deficits caused excess eviction; and pending capacity
work could starve READY publication. HTTP metrics also now read live fast counters
instead of depending on full-model observation cadence. IQ1's initial codec table
build runs before memory admission and HTTP readiness because it holds GGML's
global context-initialization lock.

## Evidence and reproduction

[Curated responses, timings, metrics and discovery](evidence/fast-serving-20261113/results.json),
[build identity](evidence/fast-serving-20261113/build.json),
[GPU regressions](evidence/fast-serving-20261113/gpu-regressions.log) and
[focused CPU/HTTP checks](evidence/fast-serving-20261113/cpu-regressions.log)
are committed. Native source identity is `4ec80e78`; subsequent documentation
commits do not change the measured server. Earlier captures in
`state/qualification/fast-serving` are diagnostic history, not substitute results.

Use [the profile guide](fast-serving.md) to select an alias. To repeat a fresh
comparison, choose a new document identifier:

```sh
python3 tools/qualify_fast_profiles.py --url http://127.0.0.1:8142 \
  --archive-records 128 --run-id NEW_DOCUMENT_ID --require-fresh \
  --output state/qualification/fast-serving/new-fresh.json
python3 tools/qualify_fast_protocols.py --url http://127.0.0.1:8142 \
  --output state/qualification/fast-serving/new-protocols.json
```

Further speed work should first measure routed IQ1 hit coverage and component
costs at a representative cache working set. The current results support the
shared serving policies and their correctness checks, not a claim that reduced
expert precision has already improved end-to-end speed.

## Precision accounting for the next pi-agent test

The full profile promotes useful experts to native FP4 asynchronously, subject
to memory admission, and uses the best ready version. Its resident IQ2/Q2
fallbacks mean that selecting `ds41` does not guarantee FP4 for every expert.
Existing `/metrics` fields `backend.owner.route_observations.total` and `native`
count committed full-profile expert selections and the subset executed using
native FP4. They are traffic counts, not counts of resident experts or HTTP
requests. Existing `[ds41-adaptive-stats]` logs expose these as `routed_total`
and `routed_hot`. These observations exclude fast-profile demand and rejected
speculative work; they are not a complete GPU-work census.

For the next pi test, start this recorder before launching pi with model `ds41`:

```sh
python3 tools/record_expert_precision.py \
  --output state/qualification/pi-expert-precision.json
```

Stop it with Ctrl-C after requests finish and an idle tail allows asynchronous
snapshots to settle. It saves periodic snapshots and reports the **test-interval
delta** as native FP4 versus compact IQ2/Q2 selections and percentages. Report
these beside TPS, including hot-version counts, capacity deferrals and any
excluded reset intervals. Do not use lifetime percentages as the test result;
do not interpret this full-profile journal as an IQ1 hit-rate measurement.
Concurrent full-profile clients contribute to the same counters, so isolate pi
traffic when attributing the result to that test.

A read-only snapshot on 13 November after qualification showed 59,637 native
selections out of 967,429 (6.16% FP4, 93.84% compact), with 51 hot versions.
This is historical server-wide traffic, **not** a pi-test measurement or proof
that those proportions will persist on a coding workload.

## Pi-loop follow-up: graph ownership and startup sizing

The first monitored pi review run exposed repeated prefill/decode phase
retirement during polls that had not admitted bulk GPU work. Commit `5ee91416`
moves the physical transition to the stager's existing pre-allocation/execution
callback. A synthetic engine regression holds a foreign stager permit while a
decoder is live: the decoder advances, the pending prompt stays queued, and
phase counts remain unchanged. Bulk, phase and mixed-profile GPU checks passed
in 8.42 seconds. The pi run was stopped for this correction and must finish on
the updated service before it counts as a successful interactive qualification.

Restart also exposed expensive serial startup sizing. Stack samples showed
GGML allocator planning and copies of per-layer history vectors. The operating
profile sweep reloaded target/draft descriptors and recomputed identical
verifier/draft proofs for each prefill row tier. A scoped sizing cache now binds
one immutable descriptor pair/backend to exact verifier results keyed by history
and concurrent-capture policy; the draft proof is shared within that scope.
Prefill proofs remain specific to their row/history geometry. Startup tier
sizing and the operating-profile sweep use this cache. No memory allowances or
topology families are omitted. Per-profile logs report history, rows, time and
the number of cached verifier proofs.

The metadata-only `ds41-prepared-dspark-descriptors --sizing-cache` mode compares
cached and uncached execution, kernel, verifier, draft, prefill and phase-credit
bounds across two supported row/history combinations and rejects a backend
mismatch. It passed against the local prepared checkpoint with executor defaults:

| History | Rows | Uncached ms | Cached ms |
| --- | ---: | ---: | ---: |
| 8,192 | 128, first proof | 5,040.1 | 4,894.1 |
| 8,192 | 512, reused proof | 4,745.7 | 1,223.5 |
| 16,384 | 128, first proof | 5,419.4 | 5,332.4 |
| 16,384 | 512, reused proof | 5,202.1 | 1,623.9 |

These are component measurements, not full startup times or inference gains.
The first verifier sweep for each history remains serial and expensive. The
source checkpoint and authenticated metadata remain unchanged. Raw evidence is
in `state/qualification/pi-agent-loop/sizing-cache-test.log`.

The second pi attempt reached more than 111K main-agent prompt tokens with
concurrent background traffic. It exposed a separate head-of-line problem:
the oldest bulk prompt retained the sole stager until its entire prefix was
complete. A background request began a 72,861-token suffix while a later main
continuation needed only a short suffix. Decode interleaving did not solve
fairness between the two prefills. This attempt was stopped for correction.

Text prefills now publish canonical bounded prefixes and resume from paged KV
and retained target features, rotating among pending slots. The service quantum
is at most 8,192 new tokens when alone and 1,024 when multiple bulk prefills are
already queued. A new arrival can still wait for the current quantum; this is
a token bound, not a wall-time latency guarantee. Only one physical stager is
retained. Ordinary short gathered-prefill rows also receive service while bulk
work is pending. Image-span staging retains its existing behavior.

The synthetic phase engine test starts a long prompt first, then admits a
33-token ordinary request and, separately, a 129-token bulk request. Each short
request completes prefill before the long one. After all prefix resumptions,
the long request's generated tokens, target features and KV snapshot exactly
match an unsliced reference. CPU endpoint tests cover repaired short remainders
and invalid geometry. The final CPU/phase pair passed in 3.77 seconds; neighboring
bulk, mixed-profile and cache-pressure GPU tests passed in 10.19 seconds.
This is a regression result; the restarted pi task must still finish naturally.

The third attempt verified alternating 1,024-token service between real prompt
slots, including a short continuation finishing before the older long prompt.
It then exposed a prefix-cache policy defect: after the main prompt reached
62,660 tokens, concurrent completion insertion preferentially evicted its
62,659-token prompt checkpoint as a redundant middle ancestor. The next main
request restored only the old 7,595-token shared head. A raw completion can
contain reasoning or tool-call tokens that the client does not replay verbatim,
so it does not subsume that prompt checkpoint. The old edit-backup classification
also incorrectly suppressed disk spill of the useful ancestor.

The cache now prefers old leaves over prompt ancestors, retains its deepest
prompt ancestor rather than counting it as reclaimable capture credit, and
protects that ancestor while capturing its own completion. Every valid committed
checkpoint remains eligible for spill. Entry/byte limits, explicit restore
exclusions, reservations, profile isolation and protected pins remain enforced;
this does not guarantee that every checkpoint fits in RAM.

A CPU regression reproduces two conversations with a shared head, a main prompt
and raw completion, then background completion insertion. The old implementation
fails by restoring only eight tokens instead of 64. The corrected implementation
restores the prompt across entry limits, byte limits and a two-victim pressure
plan, and keeps it spill-eligible. The cache and HTTP lifecycle checks passed in
6.11 seconds. Evidence: `state/qualification/pi-agent-loop/prefix-parent-red.log`
and `prefix-parent-final.log`. The third pi attempt was stopped for this fix;
interactive completion still requires the next run to finish naturally.

The fourth pi attempt retained useful prompt ancestors through 110K tokens,
then stalled while growing the execution workspace past 128K. The owner was
repeatedly probing physical headroom, with no GPU progress: approximately
20.68 GB available versus a 21.56 GB materialization requirement. Optional
prefix checkpoints were still retained, but workspace retries never requested
the scheduler's checkpoint reclamation. Successful decode reservation hid this
separate pressure path. Evidence is in
`state/qualification/pi-agent-loop/growth-128k-owner.txt` and
`growth-128k-metrics.json`.

Workspace deferral now requests scheduler reclamation after execution steps as
well as during admission. Reclamation uses the existing cold-checkpoint policy
and asynchronous disk spill; while a spill retains physical owners, another
checkpoint is not evicted. Deferred prefill output also receives the existing
one-millisecond retry backoff instead of spinning on host memory probes.
The HTTP regression keeps admission and decode reservation successful, injects
pressure only during execution, and requires actual checkpoint release before
completion. It timed out on the old scheduler and passes with the correction.
The small GPU fixture separately exercises the real workspace admission failure
and checks that its reclaim signal is consumable once, without advancing the
blocked decoder; normal execution then resumes against its reference.
The interactive qualification is still pending a naturally completed pi run.

## Growing-context scheduling refactor (November 14)

The next interactive attempt exposed a broader lifecycle issue at approximately
150K context: there were no optional prefix snapshots left to reclaim, and the
owner kept retrying an infeasible memory promise. Treating this as another
checkpoint-reclamation case would not fix it. The new resource contract is
explained in [Scheduling inference as context grows](scheduler-resource-readiness.md).
It separates metadata sizing, owner release, capacity waiting and actual
inference, and scopes demand to selected work rather than every queued prompt.

Focused CPU readiness, history-admission, slot-state and HTTP tests pass
(4.77 seconds for the four-test group). The added HTTP identity regression fails
on the previous scheduler because two interleaved requests reuse an admission
ID; the corrected scheduler passes, including pending-request cancellation and
shutdown (4.86 seconds for the full HTTP suite). The final integrated run passes all seven CPU cache/control/HTTP checks
(5.09 seconds) and all three GPU bulk/phase/profile checks (9.80 seconds).
The phase fixture includes ready peers beside blocked growth and cancellation
followed by slot reuse. Its initial failure was an invalid synthetic block
count, corrected within the production geometry guard.
These are functional regression results, **not a new throughput measurement**
and not yet a completed interactive qualification.

Disk checkpoint persistence now uses a token radix index and shared immutable
payload blocks instead of independent full snapshots. The four disk/HTTP/cache
regressions pass in 4.73 seconds. See [Disk prefix cache](disk-prefix-cache.md)
for ownership, publication, recovery and physical-budget accounting.

The sixth pi attempt completed three requests with decode rates of
20.66, 21.40 and 20.77 tokens/s. Two subsequent 26K/28K prompts advanced in
bounded quanta, then failed immediately after the 16K-to-32K workspace growth
with `mandatory workspace allocation coverage incomplete`. Pi was terminated
and the server stopped; this was not a successful qualification.

The phase qualification producer still treated configured image capability as
live encoder ownership. After the text profile released the dormant allowance,
the next bank query cleared its scoped coverage. Qualification now uses actual
encoder residency/loading, with a pre-allocation image-reservation guard and
coverage-transition diagnostics. The CPU regression exercises the real backend
vision-fact producer and bank update over consecutive history changes, while
explicitly seeding unrelated hardware facts; it does not claim to qualify an
entire model without a GPU. Profile publication was also consolidated across
growth, cancellation and idle shrink so cohort allocation authority cannot be
retained from an older proof. A further interactive run is required.


The seventh attempt passed the repaired workspace transitions: thirteen requests
completed successfully through 86K context, including a 128K-history profile
using a smaller 512-row class. It then exposed a disk-cache retention bug rather
than a workspace stall. A 96,463-token request shared 86,428 tokens with the
previous completion, but the usable 86,427-token prompt checkpoint had been
pruned in favor of that completion. Only an 8,326-token checkpoint remained
usable, forcing approximately 88K tokens of avoidable prefill.

A read-only GDB capture of the active token vector and comparison against disk
manifest keys established that mismatch; evidence is in
`state/qualification/pi-agent-loop/attempt-7-prefix-comparison.json`. The exact
checkpoint lengths now form a small disk-only regression. Calling the former
production pruning policy reproduces the failure. Removing eager ancestor
pruning preserves the correct restore after restart, with shared block bytes
still charged once and TTL/budget eviction still bounding storage. The pi run
was terminated after diagnosis and requires a fresh attempt.


The eighth attempt progressed through 274K prompts and produced a substantive
review, but did not finish naturally. At a 278,663-token request, staging stopped
at 277,680 while two fitting bulk peers continued advancing. GDB captured all
three staging positions. The committed workspace history was 278,528; the
long request needed another growth-control opportunity. Pi was stopped after
confirming this scheduling defect. Its partial review and journal are archived
under `state/qualification/pi-agent-loop/attempt-8-*`.

Bulk arbitration had three bypasses: candidate discovery stopped at the first
fit, growth was serviced only without fitting bulk work, and a fresh cohort
could start before growth arbitration. Execution and control candidates are
now collected separately; due control precedes fresh ownership, existing owners
drain, and fitting demand is revalidated after control. The strengthened small
GPU regression fails with the previous engine and passes with the refactor.
CPU readiness and history selection plus GPU bulk, phase and profile checks
pass (five tests, approximately ten seconds). These component tests do not
establish successful completion of the interactive qualification.

The run also recovered naturally from a valid client output-token limit while
writing its review. An auxiliary request disconnected after a long prefill;
therefore this attempt is not evidence that all HTTP requests met latency
requirements. No new throughput target is claimed here.


## Completed Pi task qualification — 14 November

The exact Pi agent script has now completed its review task and exited naturally
with status 0 against `8e8bb5c9`. The review reached a 293,551-token input prompt
and exercised concurrent auxiliary requests, cache reuse, and workspace growth.
See [the qualification record](pi-agent-qualification-2026-11-14.md) for evidence,
expert precision distribution, rates, and limitations. Two auxiliary first-token
deadlines were missed, so this is task-completion evidence, not an all-requests
latency pass or a new throughput-target result. Earlier incomplete attempt
records above remain historical evidence rather than the final status.
