# Resident invocation completion and replay boundary audit

This is a source audit following resident-lease leaf `4259146` (fixture race
repair `50bed1d`). No capture guard is removed, no HIP graphs are enabled and
no serving call site is changed here.

## Concrete smallest runtime boundary

In `deepseek4_paged_gathered_step`, `begin_paged_batch` validates request rows,
calls ordinary `before_graph`, uploads sample controls and begins the existing
speculation journal transaction. Graph shape selection/build, workspace
admission and input/map uploads then occur. The smallest replay-eligibility
hook is immediately before `ds4_fused_graph_compute`, after all that preparation:

1. Collect already-complete prior invocation owners without waiting. If no
   preadmitted completion slot/event is available, remain eager.
2. Try `try_resident_graph_lease` on the same backend stream. Empty proof means
   ordinary eager demand dispatch; it is not an execution error and must not
   trigger source IO to qualify replay.
3. Combine the proof with the candidate executable/arena generation owner in
   the completion slot before any capture/warmup/replay may enqueue readers.
   Recheck cancellation before submitting; an unsubmitted slot may be released.
4. Execute the graph. Record the precreated completion event on the execution
   stream after all submitted readers, on success or partial-compute failure.
5. Release invocation ownership only after event completion. Successful
   synchronous argmax/features/logits readbacks already finish this invocation,
   so polling the event at that point should not add a normal-path wait.

`begin_paged_batch` means the speculation journal transaction is already
active at this boundary; the resident API explicitly permits it. It rejects an
inspection freeze or committed transaction. Do not move/repeat publication,
restore journals early or retain a request-long precision roster. Each forward
obtains the newly published active owners/epochs; background workers can still
prepare versions and owner publication continues at its next ordinary boundary.

## Failure, cancellation and slot retirement

Cancellation after submission does not release owners. A graph failure may
leave a partial prefix on the stream before any result readback, so stack
scope destruction alone is insufficient. Event creation and completion-slot
metadata must be admitted before submission. Event-record failure requires
an explicit stream drain before releasing owners. If that drain also fails,
poison execution and retain/quarantine the bounded owner slot until device
shutdown/drain proves safety; an ordinary exception unwind must not destroy it.
No new submission is allowed on that failed owner. These error paths need a
real backend integration contract, not a destructor that silently ignores HIP
errors or assumes failure means no work was enqueued.

A fixed bounded per-runtime pending-slot owner can hold the shared resident
proof, executable/arena owner and event. Its storage belongs in the existing
pinned metadata budget. Reject replay admission when its slots are full rather
than allocating an unbounded event/owner queue. Graph/cache retirement must
first stop new submissions, wait existing completion events (or existing
stronger backend drain), then destroy executable handles, then release arena
backing and model payload owners. The current gathered success path is
synchronous, so a single active slot may suffice; this must be established
against every future asynchronous caller before choosing the bound.

A CPU fake-event test for such a future slot should cover not-ready, query
error, cancellation after submission, record failure with successful fallback
drain, failed drain/quarantine, and slot/executable eviction. Assertions must
observe owner weakrefs and callback order, not just flags. No standalone event
queue was added in this audit because its fail-closed HIP teardown contract is
not yet defined or independently reviewed.

## Distinct invocation and executable lifetimes

The expert proof lives only through its forward's completion. The captured
executable and scratch addresses live through the executable's final replay
and destruction. Retaining a baseline/native roster in a graph cache would
unnecessarily inhibit pressure/publication; it is not required when every
kernel reads live device pointer/format tables and all host-derived arguments
have been audited. Conversely, ending the invocation lease cannot retire
capture-owned scratch addresses while the executable survives.

The arena agent's current internal API is
`ggml_cuda_pool_begin_eager_graph(pool,T,M,supported)` plus retained allocation
and active-state helpers. It is default-off, eager-only, with no virtual ABI
change. Its boundary follows `luce_q8_memo.clear`; transient space resets after
all C++ owners free and retained space resets after memo owners free. Existing
stream0 ordering permits eager reuse; unsupported transitions synchronize before
freeing the arena. This is useful groundwork but not yet a capture-owner API.
A captured executable must retain stable backing/offset-plan generation. Reset
or resize that frees/reassigns captured pointers requires executable retirement
first. Provider/budget identity and GGML graph uid/generation must be checked.

Memo content also matters: capture must include all required producer kernels.
For example, a Q8 memo hit inherited from a prior evaluation could suppress a
quantization kernel during capture and replay stale data. The current
memo-clear boundary helps, but every retained memo/host cache and graph fusion
must be audited. Allocator address stability alone does not establish content
validity. Peer/multistream execution needs an explicit joined completion event;
initial qualification should stay single-backend stream0, with existing peer
and unsupported-operator guards retained.

## Review gate before an executable patch

First agree a backend-owned completion slot and arena executable-owner API,
including failed-drain quarantine. Then implement a default-off proof/counter
hook at the concrete boundary above without enabling capture. Validate missing
groups, pressure, publication between forwards, cancellation and partial graph
failure. Only after that independently qualify capture-aware pool lifetime and
measure whole-verifier critical GPU launch gaps. Summed CPU HIP API time is
not removable latency, and the FFN-only1.37ms gap remains insufficient.
