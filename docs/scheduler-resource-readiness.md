# Scheduling inference as context grows

A request that needs more memory must not stop another request that can run.
Resource preparation is control work; it is not an inference quantum. This
refactor makes that distinction explicit in the engine/scheduler contract.

## Why the interactive runs stalled

The pi review workload grows several different conversations concurrently.
It exposed interacting problems rather than one unusually slow kernel:

* Workspace demand included the final history of every pending prompt, even
  when the selected operation belonged to a shorter request. That made the
  longest pending request a barrier for the whole server.
* Previously unseen workspace sizes built allocation-proof graphs on the
  execution owner. These graphs contain no model payload, but constructing
  them can still take minutes. The same verifier was rebuilt for row variants.
* Resource deferral was represented by a generic boolean. Successful KV
  reservation did not establish that execution workspace could materialize.
  Releasing optional prefix snapshots therefore did not happen on every path.
* Saturating physical headroom at zero discarded the size of an existing
  deficit. A zero-growth profile could appear admissible while the existing
  bank plus host reserve was already overdrawn.
* Text-only work retained a 3 GiB promise for an absent vision encoder. An
  encoder must have memory admitted before it loads, but capability alone
  does not justify reserving its execution scratch throughout text serving.
* The scheduler charged requested prefill rows as completed and used total
  step wall time to allocate decode time. A resource wait could distort both
  remaining-work estimates and fairness.

The fourth attempt stalled around 134K history with reclaimable checkpoints
still resident. Reclamation corrected that path. The fifth attempt progressed
beyond 143K, then stalled at a 150K request with **zero** optional snapshots and
no outstanding disk writes. Available memory was approximately 21.65 GB against
21.78 GB of promised resources. Repeated retries could not create the missing
capacity. Raw evidence is retained under
`state/qualification/pi-agent-loop/`, including `growth-150k-metrics.json` and
`attempt-5-growth-150k-stack.txt`.

## Growth control must precede new execution ownership

A later live run exposed starvation at a 278,663-token prompt. Its staging
position remained at 277,680 while two shorter bulk prefills advanced. The
committed history was 278,528. This was not evidence that loading more model
weights or speeding up a kernel would resolve the wait: the blocked request
was not receiving its scheduled resource-control opportunity.

There were three routing defects. Bulk candidate discovery stopped at the
first fitting request, growth preparation ran only when no fitting request
existed, and a fresh cohort could acquire execution ownership before either
check. Thus the bounded growth-service counter existed but did not govern
all execution routes.

Bulk arbitration now collects execution and growth candidates independently.
At a canonical boundary it services due growth before admitting a new serial
quantum or cohort. Already active owners finish their bounded slice and
retirement completes before physical resource changes. A metadata or capacity
wait may yield to fitting work, whose demand is checked again after the
control attempt. Execution must never use readiness computed before a physical
transition. This retains the existing HTTP scheduler and model-engine ownership
boundary rather than introducing another independent retry loop.

A step-wide resource wait means every output is deferred. Final result
publication clears that wait when a fitting peer delivers tokens, a cache event,
or a request failure. Polling time alone does not clear it. This avoids losing
consumable results or requesting scheduler backoff while useful work is ready.
A production-path failure regression fails without this normalization.

The regression uses synthetic weights and a long blocked prompt alongside two
fitting bulk peers. It checks that control happens before peers finish, that
capacity waiting preserves peer progress, and that publishing sufficient
history resumes the long request. Live qualification remains separate from
these small scheduling tests; a new pi run must finish naturally before the
interactive goal can be declared complete.

## A boundary must arbitrate all operation kinds

Attempt 9 exposed a second form of the same ownership problem. A decoder at
position 294,897 required 294,913 history slots because its decode demand reserves
16 positions. The committed profile covered 294,912. Repeated debugger samples
showed this decoder unchanged while a fitting decoder advanced and an auxiliary
bulk prefill acquired another quantum. Growth service was due; the control-attempt
counter remained at 613.

The outer step could observe retiring stager owners and defer control. Later in
the same scheduling lifecycle, bulk admission could observe those owners gone,
but its candidate scan contained only bulk requests. It could therefore consume
the newly available boundary without seeing the blocked decoder. A pending
allocation proof need not set the backend's physical transaction fields, so
those fields being zero did not make the decoder runnable.

Both entry points now call `service_workspace_control`: one candidate collection
covers live decoders, planned gathered prefills, and pending bulk quanta. The same
due-control rule applies before fresh execution ownership, regardless of which
executor observes retirement. After control, execution eligibility is rechecked
against the committed profile. Existing owners still drain before physical
changes; ordinary proof/capacity waits still allow fitting peers to progress.

A scheduling-only production-boundary regression seeds a blocked decoder and a
fitting bulk request without executing a model forward. The old engine starts a
bulk round before the due control attempt and fails the assertion; the refactor
passes. The phase, bulk and serving-profile GPU suites passed in 10.21 seconds.
This narrows duplicated engine arbitration; it does not yet implement every part
of the broader refactor assessment, including per-operation wait telemetry and
profile-epoch leases. Interactive qualification remains required.

## Execution and preparation have separate states

The HTTP scheduler retains responsibility for requests, streaming, cancellation,
cache policy and fairness. The model engine owns device graphs, KV, sampling
state and the workspace. It validates the complete logical plan, partitions
runnable work from blocked work, and returns an explicit deferred row for each
planned decoder it did not execute. A deferred decoder must not change its
pending token, RNG, canonical KV, target features or speculation state.

A workspace request can be ready, waiting for an allocation proof, draining
physical owners, waiting for memory, or unable to fit the currently available
profiles. These outcomes are not interchangeable. Sizing and ordinary capacity
waiting may coexist with execution that fits the committed profile. A physical
workspace transition has exclusive ownership: execution resumes only after it
commits or safely aborts at a quiescent boundary. The transaction retains the
history and image requirements of its producer: polling for a shorter operation
cannot silently shrink those requirements. Cancellation is tied to that request's
identity and slot generation. If the bank already shrank, abort publishes another
cached, proven profile that fits its actual capacity; it never restores stale
row/history assumptions merely because the producer was cancelled.

Allocation proofs use independent authenticated descriptors and a shared sizing
cache on a metadata worker. The worker publishes immutable results; it never
mutates live graphs, model weights, bank tickets or the inference stream.
Only the execution owner retires graphs, changes resource reservations and
publishes a new committed workspace. Model destruction joins outstanding proof
work before releasing its dependencies.

The selected request determines its resource requirement. A pending long prompt
cannot raise the workspace requirement of a short prefill or a ready decoder.
Bulk staging uses its actual producer requirement; where staging still needs a
full-prefix layout, that requirement belongs only to that staging candidate.
Ready work must not starve workspace growth either: the controller gives blocked
growth bounded service opportunities between execution quanta, then reevaluates
the committed profile before executing any rows.

Admission also separates requests waiting on resources from the incoming
queue. A bounded round gives due retries an opportunity, then admits other
requests into free slots. A pending disk read or image admission does not own
the head of the line. A queued pre-slot physical transition retains an admission opportunity; another
request cannot fill the last free slot and prevent that owner from retrying.
The reader and its staging snapshot remain attached to
their original request until admission, cancellation or shutdown; trying another
request must not cancel or replace those owners.

Queued requests keep a stable admission identity across retries. A successful
admission transfers ownership to the slot and its generation; withdrawal,
cancellation, rerouting or shutdown explicitly cancels any pre-slot transaction.
The identity counter advances when a request first attempts admission, rather
than only when admission succeeds. Otherwise two interleaved requests can alias
one resource owner, and retrying can silently change that owner.

The scheduler receives a distinct wait reason only when no selected work can
execute. It backs off according to the resource involved and remains responsive
to new work and shutdown. Diagnostics name the reason, required history and
elapsed wait. A capacity wait with no reclaimable owners is not described as
pending I/O. Retiring optional expert owners uses the owner-release cadence,
not the slower host-memory-pressure cadence, so a series of small releases does
not add an artificial delay per expert. Actual prefill rows and prefill service time drive accounting;
requested budgets and proof-construction time do not count as inference work.

Text and image workspace reservations respect actual lifetimes. The exact
vision scratch bucket may leave the text profile only while the encoder is
absent. Image preparation must readmit the image-inclusive workspace before
loading or allocating the encoder. This changes neither numerical precision nor
the host memory guard.

## A committed profile describes actual owners

Configuration describes capabilities; it does not establish a live allocation.
In particular, configuring an image projector must not imply that its encoder
is loaded throughout text serving. Encoder loading, residency and unloading
share one ownership predicate with workspace qualification. A bound encoder
must have the complete image allowance before its first allocation; a dormant
encoder does not disqualify a text profile that deliberately released it.

The first real run of the refactor exposed this distinction at 16K-to-32K
growth: the text profile released the dormant allowance, but the next bank
query still qualified configured image capability as a live encoder. That
cleared the scoped coverage bits and rejected subsequent staging. The guard
was correct for its input; the capability-based producer was wrong. Regression
coverage therefore needs the actual producer and consecutive bank queries,
not only a pure policy test given manually selected inputs.

Growth, idle shrink and cancellation must publish the same complete set of
profile metadata. History, row limits, execution floor, vision allowance and
cohort geometry/allocation authority belong to one proven profile. Retaining
cohort fields from an older profile after publishing a new capacity would make
the executor's authority differ from its physical reservation. Profile
validation precedes publication; an invalid proof must leave the committed
state unchanged.

## Disk checkpoints share payloads

The old disk format stores complete, independent snapshots. Asynchronous writes
and pruning bound their impact but do not deduplicate common KV history.
The replacement uses token-prefix radix indexing and immutable, content-addressed
KV blocks. Each checkpoint manifest describes a complete restorable state and
references shared blocks, rather than embedding another copy of every tensor.
Different conversation branches can share unchanged history without depending
on an ancestor checkpoint's continued existence. Publishing a completion does
not eagerly delete its prompt ancestor: re-serialized output can make only the
prompt checkpoint usable. TTL and the unique-physical-byte budget decide
eviction.

Manifests and referenced blocks are verified before adoption. Publication is
atomic and durable. The disk budget counts unique stored payloads, and garbage
collection removes a block only after no published or in-progress checkpoint
can reference it. Startup discards interrupted publications and recovers the
index. Disk I/O, hashing and garbage collection remain worker operations; the
inference owner requests policy changes without waiting for storage.

## Validation before another pi run

Small deterministic tests must exercise the production readiness decisions:

* A workspace-blocked long prefill alongside a fitting decoder and short prefill.
* Different decoder histories, with deferred state unchanged for excluded rows.
* Sizing that remains pending for several turns without holding the owner.
* A pre-existing physical deficit, exhausted optional owners, and a fitting
  phase-specific profile; no precision reduction or arbitrary guard reduction.
* Image readiness after text releases its dormant encoder reservation.
* Cancellation and teardown during sizing; no stale results or leaked owners.
* Stable identities for interleaved busy admissions, and explicit withdrawal of
  pending ownership without cancelling an independent admitted request.
* Prefill progress and fairness accounting when work is deferred.
* Disk prefix branching, restart, eviction, corrupt/missing blocks, interrupted
  writes and orphan collection; restoring a child after deleting its ancestor.

Tests are necessary but do not complete interactive qualification. Restart the
normal server and user-provided pi script after integration. Completion requires
the script to exit naturally with its review file and goal-completion evidence;
only then send the requested completion notification.


## Qualification also covers protocol completion

The tenth Pi run progressed beyond the earlier 295K growth failure. It grew
workspace through 303,104 history entries with two decoders active, and the
main request continued generating. It did not complete the assigned review:
request `resp_0000000000000072` produced an unclosed DSML `write` call and the
server suppressed its arguments, then emitted a successful completion with no
tool call. The review file was absent. The request generated 9,531 tokens,
below its 16,384-token limit; the server logged `finish=stop`. This evidence
does not establish why the model failed to finish the DSML envelope.

A malformed buffered tool response now has an explicit `invalid_tool_call`
failure, rather than a successful empty completion. No partial file write is
executed. Token-cap truncation keeps the existing incomplete/length outcome.
The terminal error is shared with non-streaming response serialization and
HTTP status selection; completion logs also mark this outcome unsuccessful.
This improves failure reporting, not the model's probability of producing
well-formed tool syntax.

The CPU regression reproduced the old successful terminal on an incomplete
DSML write. The fixed test covers a complete write larger than 32KB, an
unclosed call ending at EOS, all three tool-capable streaming API formats,
and the existing token-cap cases. A generated failure fixture was also fed
to the installed Pi 1.5.2 Responses adapter: it raised `invalid_tool_call`
and exposed no executable partial tool call. Both CPU tests passed in 0.17s.
Raw evidence is in `state/qualification/pi-agent-loop/attempt-10-*` and
`tool-terminal-*`. Pi was stopped after identifying the fault; this attempt
is not a natural completion and does not qualify the overall goal.
