> Historical record, archived 2026-10-22. Earlier plans and pending statements
> below are superseded by the [current status](../STATUS.md) and
> [documentation index](../README.md). Retained for provenance, not as a launch guide.

# Concurrent MTP implementation plan

Normal manual launches now accept `model.mtp=true` with `server.concurrency=2..4`
for the native local HIP DeepSeek V4.1 path. The same prepared drafter is shared;
request state, target pages and mutable feature history remain independent.
Vision, distributed/remote execution, separate draft devices, fused target
modes and request-scoped draft residency remain unsupported. Full-model
throughput and HTTP lifecycle qualification remain separate from the passing
numerical component and sequence-engine fixtures.

The following plan records the original gaps and the implementation milestones.
Its older guard statements describe those milestones; the normal launch path
and typed workspace profile described at the end supersede them.

## Original implementation gap

At plan creation the runtime supported separate serial MTP and concurrent
autoregressive configurations. The implementation below preserves the numerical
loop and expert precision policy while joining their request ownership contracts.

### Initial boundary

`tools/server.py` originally rejected MTP with concurrency above one, and
`runtime/src/server/server_options.h` enforced the same restriction for direct
native launches. `DeepSeek4Backend::init()` independently rejected adaptive paged
MTP. Its drafter loading and startup reservation paths assumed monolithic execution.

Those checks protect an architectural boundary. The serial
`run_deepseek4_dspark_spec_decode()` function takes one `DeepSeek4Cache` and runs
an entire generation. It owns a feature-window ring, proposal/acceptance state,
rollback state, a target adapter and temporary drafter tensors for that call.
`DeepSeek4Backend` also holds single-session `last_logits_`,
`spec_feat_window_`, sampler and RNG state. None of these are currently a
concurrent slot's authoritative MTP state.

`DeepSeek4SeqEngine` instead owns paged slots and runs one target decode token
per slot. `reserve_decode()` reserves one token of growth for each decoder.
The adaptive gathered transport admits at most five rows, including prompt
work. It neither proposes drafts nor exposes target feature capture and
speculative rollback through its public gathered-step interface.

Several reusable pieces already exist:

- The immutable `DSparkDrafter` weights can be shared across requests.
- `SeqEngine::StepInput::allow_speculation` permits a caller to prohibit bursts.
- `DecodeOutput::committed_tokens` plus its final pending `token` can carry a
  burst. The scheduler already consumes and validates that contract.
- Slot-local paged KV, compressor/indexer/HC state and Engram history already
  exist, with prefix retention and bounded-state checkpoint machinery.
- Serial MTP has bounded rollback, accepted-row routing/sample transactions,
  and explicit physical-memory admission. These are the reference semantics
  to reuse, rather than replace with full-context snapshots.

Removing the launch checks would therefore not enable concurrent MTP. It would
bypass ownership and memory assumptions or leave the concurrent engine running
AR without the requested feature.

## First slice: extract one bounded serial round

The first implementation should preserve serial behavior before touching paged
serving. Extract the current loop into a session and a bounded round operation.
Keep the existing whole-generation function as a wrapper that repeatedly calls
the round operation. Preserve the existing numerical graph, proposal widths,
sampling rules and rollback behavior.

The session should own durable request state: committed position, pending seed,
feature-window contents and valid length, sampler/RNG linkage, budget state,
acceptance counters and adaptive proposal-width history. It must make ownership
and lifetimes explicit. Shared immutable weights and reusable execution scratch
are separate from that state. A round returns accepted durable tokens, the next
pending token, captured features, termination status and proposal counters.
Scratch or transaction leases must not escape a completed round accidentally.

Tests should compare the wrapper against repeated rounds on the same random
small model, including q1 and wider proposals, rejection at compressor
boundaries, zero acceptance, EOS, output caps, sampling and cancellation.
Check emitted tokens, final cache position, bounded states, feature-window
contents and aggregate counters. Interleave two independent session objects to
prove that one session cannot overwrite the other's state. Model-free scripted
proposal/acceptance tests should cover lifecycle and accounting without a GPU;
existing numerical verifier fixtures should cover the unchanged GPU path.

This is a useful, independently reviewable commit series. It does not enable
concurrent MTP by itself and depends on no paged implementation.

## Add the missing paged target contract

After the round API is stable, add a target adapter that binds a speculative
round to one paged slot. Preserve absolute token positions and the distinction
between a committed token and the sampled token still pending execution.

The adapter needs feature capture for the configured target layers, including
a bounded tail from cold bulk prefill, ordinary decode and restored-prefix
continuations. The prefill dependency planner must account explicitly for these
capture consumers; it must not silently discard their required rows or restore
the old full-prompt FFN work merely to collect a small tail. A prefix must either
retain the required bounded feature tail or rebuild that tail correctly before
MTP; missing features must not masquerade as a valid warm draft context.

Before verification, reserve the slot's proposed page growth and save only the
state that verification can overwrite: touched KV/ring tails, compressor and
indexer state, HC state, Engram history and relevant counters. On rejection,
restore precisely the uncommitted suffix and release surplus pages. Shared
prefix pages must remain immutable; writing a partial shared page requires a
private copy. No full 64K KV copy or export to a second dense cache is acceptable
as the normal round operation.

Use the existing accepted-row registry transaction semantics so rejected
forwards do not become calibration samples. Expert ownership remains
invocation-local; this introduces no per-sequence expert-version roster and
does not rewrite historical KV when an expert changes precision.

Qualify the adapter against a dense serial reference on small random models.
Include acceptance/rejection at page and compressor boundaries, shared-prefix
copy-on-write, continued q1 equivalence, cancellation, slot reuse and another
slot remaining byte-for-byte unchanged. These tests are prerequisites for
removing the paged MTP guard.

## Integrate bounded rounds with the scheduler

Start with one speculative burst per scheduler iteration, selected fairly
among eligible decoders. Other active slots must still receive their ordinary
decode work. Execute those graphs sequentially when necessary: a five-row
speculative verify plus three ordinary decoders does not fit the existing
five-row gathered transport. Batching several independent speculative bursts
is a later optimization, not required for the first correct implementation.

`reserve_decode()` must reserve each selected burst's maximum page growth.
When it does not fit, the existing scheduler retry with
`allow_speculation=false` must safely reduce that iteration to q1. A bounded
round must respect the remaining output allowance and the scheduler's budget,
constraint, stop and cancellation authority. Never commit extra user-visible
children and then simply omit their accounting.

Track proposals and accepted proposals per request in scheduler slot state.
Populate terminal streaming/nonstream usage from what actually executed;
`spec_decode_ran=true, accept_rate=0` is distinct from an AR fallback. A slot
must clear all session state and leases on retirement, failure and reuse.

Use one shared drafter weight allocation and one serialized, admitted scratch
arena initially. Book persistent per-slot feature state and bounded rollback
space explicitly. Extend the current MTP handoff and workspace-profile checks
for this paged ownership model; the serial assumption that borrowed prefill
scratch cannot overlap a fresh prefill must not be copied into concurrent
serving unchanged. Finish and fence the borrowing phase before the next bulk
prefill begins. Memory pressure must preserve request progress and must not
leave a slot waiting for a lease that its own cohort prevents from retiring.

## Review and qualification order

1. Extract the serial session/round API and prove serial equivalence.
2. Implement paged target capture and rollback with focused numerical/state
   tests. Memory admission can be developed alongside this against the agreed
   lifetime contract, without enabling launch paths yet.
3. Add scheduler round selection, page-growth reservation, cancellation and
   per-request telemetry. Use fake-engine tests for fairness and lifecycle.
4. Combine the pieces and qualify two short real HTTP streams, then continued
   requests with shared prefixes and deliberate rejection/cancellation.
5. Run bounded long-context tests, including 64K, reporting per-stream and
   aggregate decode rates, prefill cost, acceptance, memory and cache reuse.
   Remove the serial-only checks only for the qualified combination.

Each stage should land as a small coherent change with its own tests. No stage
should claim simultaneous multi-stream MTP based only on separate serial-MTP
and concurrent-AR measurements.

## Risks in the pending concurrent AR qualification

The next 64K concurrent test remains important independently of this plan.
Component cone tests and earlier short HTTP tests do not prove full-model
long-context paged execution or output quality. Use the normal clean launcher,
AR configuration, and enough maximum context for the actual tokenized prompt,
chat framing, generated output and continuation suffix. Setting the context
limit to exactly 65,536 while asking the client for a 65,536-token body is not
sufficient. The default paged pool scales with maximum context times slot
count; retained prefix pages and private partial-page copies also need headroom.

The qualifier distinguishes runtime accounting from marker recall/leakage.
Markers and response IDs are useful behavioral checks, not proof that every KV
row is correct. Its default 64 output tokens also need not keep the first cold
decoder alive through the second long prefill. Report two admitted requests
separately from a witnessed two-decoder interval; use an explicit output budget
or the short cached continuation phase to establish the latter. Do not extend
the ten-minute cap silently or infer parallel model execution merely from
overlapping HTTP request lifetimes.

## First extraction checkpoint

The serial implementation now uses internal `DSparkRequestProgress` to own its
CPU request progress: absolute position and pending seed, emitted-token and
acceptance counters, width controller/history, and bounded captured-feature
window. The existing numerical round runs through `advance_round()` exactly
once per call. The outer serial function still repeats those calls until its
request ends. Cancellation without a completed step does not invent progress;
EOS, failure and output caps make the state terminal. Feature-window arithmetic
and numerical draft/verify/rollback operations retain their existing order.

This initial internal boundary was deliberately synchronous. The subsequent
owning-session extraction below replaces its stack numerical closure with a
member round, while retaining explicit whole-call request/model borrows and
workspace exclusion. It is still **not** qualified for interleaving sessions. The production translation unit compiles, and a
model-free CPU fixture exercises the extracted state with interleaved requests,
feature-tail replacement, pending-versus-committed accounting, zero acceptance,
q1, output limits, explicit stop, cancellation, exceptions and reentry. Numerical
serial-equivalence GPU qualification remains required before calling the
extraction fully qualified.

The next ownership change is concrete: make the target/rollback/drafter scratch
and borrowed workspace phase an explicit serial execution owner, separate from
request CPU state. It must release or fence round-local transactions and any
shared graph overrides before another request can execute. That owner also
needs an explicit lifetime contract for the sampler/RNG, budget and callbacks.
Only after those dependencies survive across calls safely should a resumable
numerical session be exposed or connected to paged slots.

## Serial continuation handoff

Serial MTP now optionally returns a coherent end state to its backend. Its last
emitted bonus was previously pending execution, and the fast argmax verifier
had no full accepted-boundary logits to return. Consequently the backend
correctly invalidated snapshot eligibility after every speculative generation.

The local backend now asks the executor to consume that already-emitted token
with one final q1 target forward. This emits and samples nothing, changes no
budget/proposal/acceptance counters, and is included in decode wall time. Its
full logits, exact cache position and updated bounded feature tail are handed
back together. The accepted q1 forward uses the existing journal transaction;
no expert-version roster is introduced. The ordinary cache-position/logit
validity guard and canonical rendered-token match remain required before a
live alias is published. A final token absent from canonical rendering cannot
be cached past that mismatch.

Cancellation, malformed/nonfinite handoff output and execution failure publish
no end state. The handoff is single-attempt, preventing double consumption.
Cluster execution retains its existing behavior rather than adding an
unqualified final collective. The CPU fixture checks pending-token position
after a rejected wider verify, EOS and output-cap endings, unchanged emitted
and proposal counts, valid feature/logit handoff, cancellation before/during
consumption, duplicate finalization and failure. Production backend and DSpark
translation units compile independently. The random target-q1 fixture also
checks exact logits/features/retained state and rejected learning-journal
publication. Full speculative-loop and long HTTP qualification are distinct
from that component evidence.

## Numerical owner checkpoint

`DSparkSerialExecutionOwner` now owns the real serial target adapter, snapshot
CPU backend, rollback buffers, telemetry, draft shim and optional workspace-phase
lease. Destruction retires rollback buffers and target snapshots first, frees
their CPU backend next, then returns phase credit. This also closes the previous
exception path in which a return through unwinding could bypass the manual
`ggml_backend_free()` call. A CPU-only test uses this actual private owner and
real GGML buffers to verify their free order on both normal return and an
injected exception; it does not substitute a second ownership implementation.

This checkpoint changes no numerical operation or launch capability. The
subsequent owning-session extraction below moves scratch vectors, sampling
row pool, latched policy and optional cluster closures out of the outer serial
function. Cache/model/drafter and sampler/budget/callback bindings remain
explicit whole-call borrows. The whole-generation wrapper and
final q1 continuation handoff remain in place.

The following extraction completes the scratch/config/member-round split.
Request bindings must still outlive their session, and round-level resources
must be released before a different request can use them.

## Owning-session extraction, before interleaving

The private `DSparkSerialSession::Impl` now owns latched configuration, request
progress, numerical resources, scratch vectors, sampling row pool, timings and
optional cluster split state. `initialize()` constructs that state;
`numerical_round()` is the original draft/verify/accept/rollback member body;
`step()` runs exactly one such round; `finish()` preserves terminal metrics and
the final q1 continuation handoff. The original public function is a looping
compatibility wrapper. It appends output before invoking the original caller's
token callback, and the session owns its own bounded last-round token buffer.
It retains no caller output-vector pointer.

A normalized source comparison confirms the numerical round is unchanged apart
from member dereference and output-storage ownership names. Production source
compiles, and the actual-session CPU test covers independent instances,
cancellation before execution, wrapper behavior, lifecycle guards and exceptions.
This is not numerical equivalence evidence: existing random fixtures construct
target weights, not a complete DSpark drafter. A synthetic drafter must supply
its decoder core, feature projection/norm and Markov-head tensors before a
random full-step/wrapper numerical differential test can exercise proposal and
rejection paths. The existing real target-q1 handoff fixture covers a different,
smaller contract.

The next change is **round-scoped shared-resource leasing**, not another owner
wrapper. Default MTP's single `PinnedMtpRollback` view is still held by the
execution owner between steps; its `leased_` flag prevents another session
borrowing it. Release that view after stream completion at each yield while
retaining the physically pinned arena itself. Journal transactions and graph
overrides must also be retired, and any launched asynchronous draft probe must
be waited even when admission/snapshot setup fails. The optional incremental
drafter context-KV cache additionally needs request-generation identity or
per-session ownership; its current drafter/backend/position key cannot safely
identify interleaved conversations. Until these changes and interleaved
numerical tests pass, the internal member-step API must not be used to bypass
the serial-only MTP guard. Reference-exact whole-call workspace-loan policy is
unchanged by this extraction.

The next boundary is now implemented for the normal local profile. Each step
exclusively enters the DSpark execution domain, waits for any asynchronous
probe, retires its rollback views after their copy fence, and releases the
domain before returning. The model-owned locked arena remains allocated and
charged; another session may borrow its storage. Journal transactions remain
round-local. Full-snapshot and cluster sessions retain whole-call exclusion and
report that they cannot yield. Profiling ranges also end within the call.

A session captures the registry's request sampling identity when initialized,
restores it on every round and final handoff, and flushes accepted observations
before yielding using the existing bounded journal readback. No expert-version
roster is attached to a sequence. Incremental projected K/V windows belong to
their session; projection graphs and input staging remain shared under the
execution domain. Switching sessions preserves each window and its append
geometry. Previously, switching forced a full projection with a different GEMM
shape from an isolated append, measurably changing draft hidden states.

The actual-owner CPU fixture verifies locked-arena reuse after normal and
exceptional retirement, probe cleanup, cancellation, and exclusion of another
round while a full-snapshot session is alive. These lifecycle checks do not
qualify concurrent serving. The synthetic numerical fixture now also checks
isolated versus alternating sessions; paged target verification and scheduler
integration remain required before the launch guard can change. The borrowed model, cache,
backend, request budget and callback bindings must outlive their session.


`ds41-gpu-dspark-session` uses the shared synthetic target and a complete small
drafter. It checks acceptance and rejection, optional incremental context both
off and on, exact per-round draft hidden states, target cache/features/logits,
committed tokens, valid activation records with distinct request identities,
and reborrowing the shared pinned rollback arena after every yield. Controlled
vocabulary/Markov heads force the two acceptance cases; the attention, FFN,
hyperconnection and captured-feature computations remain nontrivial. This is a
correctness fixture, not a checkpoint quality or throughput result. Full-snapshot
and cluster interleaving are excluded.

Each optional projected context owns two F32 windows. The declared persistent
payload is `2 * head_dim * sliding_window * draft_layers * sizeof(float)`:
512 KiB per synthetic session and 1.5 MiB per official three-layer session.
The current serial allowance contains one such window. Future paged startup
planning must reserve this size for every additional simultaneously live slot;
a serial reusable workspace promise cannot be credited to all slots. Actual
backend buffers retain separate mandatory-bank physical tickets, are fenced
before free, and are released on session completion. The numerical fixture
checks distinct buffers and ownership retirement for both sessions.

## Memory planning contract

`PagedMtpMemoryGeometry` describes the metadata and bounded owners a future
paged MTP startup must admit. Its producer supplies the artifact allocator's
complete immutable weight charge, target capture width, draft context geometry,
verification row bound, the execution owner's shared round scratch size, and
`deepseek4_paged_mtp_rollback_bytes()` from the target adapter. These are internal
planning inputs, not user memory budgets. Scratch includes the current verifier's
captured features; the planner rejects a bound smaller than those rows.

`plan_paged_mtp_memory()` counts the immutable drafter once, one feature tail and
projected context per admitted slot, and one serialized round/rollback arena.
The possible zero-context host window is also counted per slot. With three
captured 5120-wide layers, a 128-token window, and three 512-wide draft layers,
that is 7.5 MiB of target features, 1.5 MiB of projected device windows, and
0.75 MiB of possible host context per slot. The existing host fallback uses a
`std::vector`; reserving its capacity does not establish pinned allocation.

An optional typed MTP geometry extends `startup_workspace_plan()` with those
workspace owners and reports the shared weights separately. The MTP permanent
reservation uses only that shared weight charge; it must not add the bank's
slot/scratch owners a second time. Existing serial and autoregressive plans
remain unchanged. The new pure planning tests establish arithmetic and ownership
counts, not a working paged MTP launch: startup wiring, admitted owner allocation,
pinning, lease exclusion, and the numerical adapter still require integration.

## Paged target capture and rollback foundation

The gathered target interface now accepts explicit capture-layer IDs and a
caller-owned output span. Its graph emits the same mean-over-hyperconnection
features used by the serial drafter, in token-major order. Capture layers are
part of the graph-cache key; ordinary gathered calls retain their existing
interface defaults. This captures only the rows passed to that gathered call.
It does not yet preserve the cold bulk-prefill or retained-prefix feature tail.

`DeepSeek4PagedMtpRollback` is a bounded storage primitive for one slot and at
most five target inputs. Its checked size helper includes that slot's raw ring,
compressor/indexer state and Engram history, plus only the compressed/index
rows those inputs may overwrite. The caller supplies an admitted arena and
keeps both it and the target cache alive until the round is fenced. Restoring
returns to the pre-round state; a rejected round then replays its retained
inputs. Page reservation, private writable-page ownership, scheduler position
and accepted-row calibration transactions remain the enclosing round owner's
responsibility. A range-checked block ID alone is not proof of copy-on-write.

The random two-layer GPU fixture verifies three gathered inputs against three
independent single-input paged forwards, then retains zero, one or all three
inputs and checks the next actual forward. Features, logits and continuation
results match exactly; a different slot's rolling state and compressed/index
pages remain unchanged. The CPU fixture separately crosses a page/compressor
boundary and verifies restoration and admission bounds. These are storage and
numerical component checks, not concurrent MTP serving qualification.

The same GPU fixture records a dense-cache comparison with all compressed rows
visible. Dense fused decode reads the current KV through its F16 persistent
ring, whereas gathered attention retains the current transient F32 row. Thus
cross-path features and logits are diagnostics, not an exact-equality or model
quality gate. One observed synthetic run had feature NMSE 6.76e-5 and logit NMSE
1.62e-4; this does not define a universal error allowance. The exact paged
single-input reference is the rollback and batching oracle. This distinction
must remain visible when connecting the adapter to the scheduler.

For paged target execution, `SeqSlotManager::reserve_target_round` now supplies
an actual pool-backed, move-only reservation for one to five input rows. It
uses ordinary prefix admission: completed pages remain shared and a partial
prefix tail is copied into a private page. Before returning, the reservation
checks that every page touched by the burst has exactly one pool owner. Its
block table includes read-only shared prefix pages and pads future entries to
the model context stride. No gathered-page sharing guard is removed.

The reservation stages host positions and token history without committing
them. The target adapter must restore rejected numerical state first, then
roll the reservation back; an uncommitted reservation also rolls back on scope
exit. Acceptance commits only after the target has completed successfully.
`commit(retained_rows)` keeps the accepted prefix and rewinds only the rejected
host suffix, without releasing and reacquiring retained pages.
The slot-generation check prevents an old reservation from changing a retired
and reused slot. The pool and manager must outlive all reservations, and model
rollback storage remains a separate admitted resource. A CPU fixture uses real
pool/prefix ownership and physical-page markers to verify a three-row burst
crossing a page boundary, immutable-prefix sharing, unchanged other-slot and
checkpoint payloads, exception cleanup, retry destinations and commit. Actual
paged numerical verification and scheduler integration remain separate checks.

### Enclosing paged target round

`DeepSeek4PagedTargetRound` now combines the numerical primitives with the
pool-backed `TargetRound` reservation and the actual adaptive-registry journal
transaction. One synchronous execution owner keeps the model, backend, cache,
slot manager and pool alive; the round retains its admitted pinned scratch
through the final fence. It is move-only and cannot escape that execution
owner. Its scratch-size helper includes embeddings, full verify logits,
captured features, bounded rollback and page-table/row controls.

Verification leaves both host progress and routing/calibration observations
tentative. Full acceptance commits the existing journal and pool prefix without
a second target forward. Partial acceptance discards the tentative journal,
restores bounded target state and replays only retained inputs before committing
the host prefix. Cancellation restores state and releases staged page growth.
An irrecoverable restore or host-commit failure poisons the enclosing execution
owner instead of allowing inference to continue against uncertain cache state.

Tentative features are available separately for verification. The owning
`features()` span becomes available only after successful commit and contains
only retained rows. Its owner preserves storage lifetime, not immutability:
the session must consume or copy it before shared round scratch is reused.
No per-sequence expert-version record is introduced.

The actual-registry random-model test retains zero, one and all three verified
inputs, cancels an executed round, and rejects malformed row metadata. It checks
exact accepted route increments, absence of rejected suffix samples, deferred
host position and exact retained logits against independent q1 paged forwards.
This qualifies the one-slot target transaction. The drafter/session injection,
bounded cold/prefix feature tail and scheduler connection remain separate work;
serial-only launch guards remain in place.

The existing session now has an injected numerical-target boundary. Its single
proposal, Markov correction, sampling and acceptance loop is shared by dense
compatibility calls and `DSparkTargetSession`. `DSparkTargetOperations` owns one
tentative target verification through `commit(retained_rows)` or `cancel()`;
it supplies argmax, optional logits and captured features, while the existing
shared target facade continues to provide embedding and output-head projection.
The injected profile has no dense cache and refuses full-snapshot/cluster modes.
It delegates accepted-state rollback and journal ownership to its target adapter.
Each public step also accepts a remaining output budget and a q1-only fallback,
and returns emitted tokens and accepted/proposed deltas. Transaction cleanup
runs on exceptions as well as ordinary yield and final pending-token handoff.

This extraction alone does not enable paged serving. The unchanged synthetic
serial and interleaved dense fixture still matches exactly, including optional
incremental context. The injected path requires its own paged numerical tests.
It also still needs the separately admitted mutable feature-window binding:
the compatibility request state currently retains a legacy host vector, which
must not become an extra untracked paged-session allocation. Prefix/tail owner
transfer, final-state views, scheduler integration and launch qualification remain
separate required changes. The concurrent-MTP launch guard remains in place.

### Synthetic 64K address qualification

`ds41-gpu-paged-mtp-target-64k` advances only host page/slot accounting to
position 65,535 and seeds persistent KV and compressor state with zeros. It
forwards no prompt. Its two random target layers use compression ratios 2 and
128, so a three-input burst crosses both a physical page boundary at 65,536
and compressor emission boundaries. It exercises the actual admitted target
adapter, private-page reservation and adaptive observation transaction.

Zero, one and all three retained inputs, plus executed cancellation, match
independent q1 paged verification exactly for logits and target features. The
next actual target forward also matches exactly after each decision. Accepted
route increments and sample positions exclude rejected inputs; every byte of
the other slot's compressed/index pages and its bounded rolling state remains
unchanged before the reference slot is advanced.

One observed component run allocated 86,952,448 bytes of paged cache,
1,122,304 bytes of admitted round scratch and 800,256 bytes of bounded rollback.
The first three-row verification took 88.9 ms; subsequent cases took
20.6–21.4 ms. Full acceptance committed in 0.035 ms, one-row retained replay in
11.9 ms, and cancellation in 0.279 ms. These include component graph execution
and applicable graph construction; they are neither full-model throughput nor
64K prefill measurements. The zero history deliberately qualifies long-address
and transaction behavior, not realistic attention quality or request latency.

Cold prefill retains only the final drafter window at requested target layers,
using the existing HC mean and admitted pinned storage. Each slot transfers
that mutable window to its request session; prefix checkpoints own immutable
copies. Admission includes at most MAX_PREFIX_CHECKPOINTS cache copies, one
active evicted alias per other slot, and the pending checkpoint copy (a total
of MAX_PREFIX_CHECKPOINTS + slots), plus one shared bounded HC readback arena.
Restored immutable tails must be seeded into an admitted mutable window before
update. Normal gathered prompt suffix rows append captured features so the
valid tail ends at the actual committed token position. Missing or discontinuous
features remain explicitly unavailable rather than serving as warm context.

The injected session requires a separately admitted mutable feature window.
Its request state writes directly into that mapping, including when cold
prefill transfers the same mapping as its incoming tail. An immutable prefix
tail is copied once into the request's own admitted window. Final handoff
returns an owning feature view rather than copying a second full window.
The legacy host vector remains only for dense compatibility. Prefix/tail owner
transfer into the real scheduler and launch qualification remain required. The concurrent-MTP launch guard remains in place.

### Public sessions over real paged target transactions

`DeepSeek4PagedDSparkTarget` now connects `DSparkTargetOperations` to the
admitted one-slot target round. It validates the slot generation and absolute
position, obtains actual registry observation rows after the session restores
its request identity, and copies verification outputs before shared scratch
can be reused. The public `DSparkTargetSession` continues to run the existing
drafter, sampling and acceptance implementation.

The two-slot random-model fixture compares alternating public sessions against
isolated paged sessions. It covers accepted and rejected drafts, q1 fallback,
per-step output allowances of two, one and three tokens, and cancellation of one
request while the other completes. Tokens, logits, target feature tails, all
slot-owned cache bytes and actual learning-record activation/routing bytes
match exactly. Another slot's cache, host position and admitted feature window
remain unchanged across each step. The two accepted streams produce distinct
request IDs in real GPU calibration records. This remains a numerical component
qualification, not scheduler or HTTP concurrency qualification.

That test also exposed retained Markov-head graph allocator/staging tickets at
model teardown. Head caches now have explicit calling-thread retirement and
RAII cleanup, including the legacy step/top-k allocators. The owner fences its
backend before release. A process-wide drafter generation invalidates graph
identities but cannot free another thread's allocations. Normal serving joins
the numerical worker in `LuceEngine::stop_serving()` before backend destruction,
so its thread-local cache destructors run while the backend remains alive;
explicit same-thread drafter release also retires that thread's caches. The
fixture now passes provider detachment and the final zero-bank-usage check.

### Scheduler wiring under qualification

The DeepSeek4 sequence engine now gives each selected decoder one bounded
DSpark round per scheduler iteration, using the shared numerical target adapter
and the existing draft/acceptance loop. Remaining output capacity limits every
round. Page reservation covers its largest possible burst; a failed reservation
retries q1 before parking a request. A q1 fallback retires the private draft
session, while ordinary target feature capture preserves the warm tail needed
to initialize it again. Accepted/proposed counts travel with decode results into
streaming and nonstreaming request usage.

Each slot owns its mutable admitted feature window and request session. The
initial immutable prefix alias is released after seeding; current feature interval
metadata is refreshed after every round. Retirement destroys the session before
releasing its pages and feature mapping. If delivery stops inside a burst, the
whole live suffix is discarded: only separately captured prompt checkpoints are
reusable, so unstreamed speculative suffixes cannot become prefix hits.

This is scheduler wiring, not completed launch qualification. The concurrent-MTP
launch guards remain. The public two-slot session/target numerical fixture and
the CPU HTTP scheduler fixture cover their respective boundaries. The integrated
DeepSeek4 sequence-engine GPU fixture now also passes its six greedy profiles:
changing burst limits, q1 fallback, cancellation, slot reuse and prefix restore
match isolated q1 KV/features and learning records. It exposed and verifies the
fix for confusing a per-iteration output cap with the session lifetime. The
sampled extension also passes four top-k-1 exact-reference cases and two
top-k-8 lifecycle checks, preserving the original greedy cases. Startup
ownership admission and full-model runs remain separate gates. The per-slot request scratch described below accounts for working
payloads and sampler history; feature-window admission alone is insufficient.

The sequence engine also allocates a separate admitted pinned request-scratch
slab for noise embeddings, draft/confidence hidden outputs, padded head inputs,
and current target feature/logit transfer buffers. Bounded output interfaces
check capacity before graph execution or copies; dense compatibility callers
retain their vector wrappers. Current verification features remain stable across
target commit/replay, and logit consumption shares the same bounded storage.
The workspace planner includes this per-slot slab. The sampled workspaces below extend this same ownership contract. Existing
unsupported-path guards remain until integrated qualification.

Sampled request scratch now also contains five independent bounded sampler
workspaces and an admitted token history limited to context plus the pending
output token. The distribution algorithm is shared with the compatibility
sampler; penalties use a bounded vocabulary-count array instead of heap hash
tables. Per-row probabilities, double masses and nucleus candidates live in the
request slab, so parallel row workers do not share mutable buffers. CPU tests
compare distributions and draws exactly with the existing sampler across
temperature, top-k, nucleus and penalty settings, while forbidding heap
allocation during bounded distribution construction. Native engine numerical
qualification and existing launch guards remain separate acceptance gates.

Startup admission now reads the configured drafter's GGUF descriptors before
loading target weights. GGML's allocation-size pass supplies the native weight
bound without allocating or reading the weight payload. Capture layers, draft
window/layers, embedding width, vocabulary and block size populate the typed
MTP workspace plan. The target's real paged-cache plan supplies bounded raw
state and compressed-row rollback geometry; startup and execution share the
same target scratch layout. The registry retains that metadata-derived weight
ceiling during load transitions instead of substituting a fixed paged promise.
Paged target execution owns its rollback/journal arena, so loading its drafter
does not also allocate the dense executor's short-snapshot owners. Serial
compatibility keeps those owners. Remaining workspace is checked against the
complete admitted bank, including paged state, rather than against the smaller
dense diagnostic allowance. Launch qualification remains required.

### Normal launch and workspace domain

A completed paged-MTP startup plan stores its workspace byte count on the target
weights. This is a loader-produced fact from draft metadata and the target cache
producer, not a configuration switch. A distinct qualified workspace profile
requires that fact, the existing native HIP/fixed-model checks, no released
workspace borrowers, and the existing physical 1 GiB opaque platform reservation.
Unplanned MTP, PFlash, vision and distributed modes do not inherit this profile.
Its decision enables the bulk stager while keeping the AR-only late-attachment
latch separate; compression/PFlash remains blocked in both qualified profiles.

The ownership audit covers each additional mutable domain: target rollback and
readback share the admitted target arena; noise, hidden outputs, verification
payloads and sampler arrays use bounded request slabs; feature windows transfer
admitted owners; projected draft context and graph/pool allocations use the same
mandatory provider. Drafter weights are separately reserved from artifact
metadata. The injected target never creates the dense rollback receipt borrower,
and paged loading skips the dense snapshot/journal owners. Same-backend placement
keeps platform handles and streams within the existing opaque domain. Any
released-workspace borrower or missing opaque reservation removes qualification.

A drafter load/unload control refuses active sequence owners. Shutdown first
retires the sequence engine, including abandoned sessions, before stopping the
registry or freeing drafter weights. Drained prefix snapshots contain independent
target state and feature mappings; they do not borrow drafter tensor addresses.
Actual full-model startup, cold bulk prefill, continuation and HTTP control
qualification still need to be recorded separately from these source contracts.
