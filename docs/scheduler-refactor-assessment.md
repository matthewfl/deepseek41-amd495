# Context growth and scheduler refactoring

## Assessment

Growing context exposes a lifecycle problem, not just a slow kernel. The HTTP
scheduler chooses decode and prefill slices, while the model engine independently
chooses workspace growth, serial bulk staging, and cohort ownership. Each layer
has useful responsibilities, but execution eligibility and control fairness are
currently distributed across multiple branches. A local rule can therefore be
correct without governing every route into execution.

The clearest example is the live stall at 278K tokens: fitting bulk peers kept
running while a blocked request did not receive its due growth-control turn.
Candidate discovery, growth servicing, and cohort admission each bypassed part
of the intended arbitration. The regression fixes those bypasses, but this is
also evidence that the decision structure needs simplifying.

Not every long pause has that cause. The current interactive qualification has
also shown progressing prefills that exceeded the client's 900-second timeout,
and long repetitive thinking generations. Generated-token counters corroborated
the latter: they were not duplicate streaming events. A focused read-only audit
found no demonstrated position truncation or lost KV state during workspace
replacement. That does not establish the cause of repetition. Scheduler changes
must not be presented as a proven cure for numerical or model-quality issues.

## Intended structure

Keep HTTP protocol, cancellation, streaming and request admission in the server.
Keep device execution and physical resource ownership in the model engine.
Within the engine, introduce one arbitration point used by decode, serial
prefill and cohort prefill. Executors should receive an admitted action rather
than rediscovering fairness or deciding to start resource growth themselves.

Each scheduling turn should follow this sequence:

1. Collect completion and cancellation events, retire finished owners, and
   publish results already produced.
2. Describe candidate operations without mutating device state. Each candidate
   identifies request/generation, operation, actual next-slice demand, readiness,
   blocking dependency, and time since its last service opportunity.
3. Choose either execution under the committed profile or resource-control work.
   Aging must apply across all execution paths. Counted turns bound opportunities,
   not elapsed latency: a long nonpreemptible slice still needs an explicit limit.
4. Acquire a lease for the chosen action against the current profile epoch.
   Revalidate after any resource transition; reject stale plans before execution.
5. Execute a bounded slice and return explicit progress, completions and blockers.
   No branch should start a fresh cohort or stager outside this admission point.

A physical transition has a single lifecycle: requested, sizing, waiting for
capacity, draining owners, committing, then ready or cancelled/failed. Background
sizing publishes metadata only. The execution owner alone changes physical
allocations. Existing safe fencing and complete profile publication should be
preserved, not rewritten casually.

Waiting belongs to individual operations. A fitting peer's token or failure must
be delivered even when another operation is blocked. Server-wide sleep is allowed
only when no action or result can progress. Wakeups should follow dependency
completion, cancellation or new arrivals; timed polling remains a fallback for
host pressure, not the definition of readiness.

## Scope and migration

First extract the common candidate description and arbitration policy, keeping
existing executors and numerical behavior. Route serial and cohort admission
through it before removing the old conditional paths. Replace duplicated growth
flags and selection rules only after the common controller owns their behavior.
Do not introduce another scheduler beside the existing two.

Next make resource transactions and execution leases explicit, with request
identity and profile epoch in their interfaces. Distinguish useful progress,
control progress and waiting in the result contract rather than repairing a
global wait flag after execution. HTTP remains the consumer of those results.

Finally remove obsolete paths and update diagnostics. Record per-operation queue
age, blocker, dependency age, control-service opportunities, slice duration and
profile transition. This lets a stalled request explain what it is waiting for
and which owner can release it, instead of requiring repeated debugger probes.

## Validation

Use a fake clock and synthetic candidates for exhaustive short scheduling tests:
interleave growth, fitting peers, continuous short arrivals, cancellation, sizing
completion and owner retirement. Assert bounded service opportunities, no stale
lease execution, and delivery of all completed results. Include randomized state
sequences with reproducible seeds and invariants checked after every action.

Then use the existing small production-engine fixtures to prove that serial,
cohort and decode executors obey the same admission decision. Exercise growth
boundaries, cancellation during drain, and capacity waits without loading a full
model. Preserve the existing RED/GREEN regressions for bypassed growth and lost
result publication.

Only after these pass should a server restart and the exact pi qualification
exercise the integrated lifecycle. Do not stop a live run merely to try an
unverified policy. The current run remains an observation source; it has not yet
completed naturally. Refactoring success requires both scheduling invariants and
interactive evidence, not simply fewer flags or a new class name.
