# Opt-in resident invocation ownership API

This prerequisite adds ownership APIs only. No serving call site, provider
capture guard, HIP graph setting, allocator policy or journal path changes.
Event-held integration is intentionally left to a later change.

`BaselineCatalog::try_resident_snapshot(cancelled, accepts_group)` attempts one
mutex acquisition and atomically proves all catalog groups present and healthy,
ready with no pending reclaim/drain/failure/stop. It allocates its shared
control block and strong Group vector from the existing pinned owner metadata
pool, records generation and physical resident bytes, and returns empty on
contention, cancellation, coverage rejection or allocation failure. It performs
no source reads, loader calls, condition-variable waits or drain grants.
Callbacks must be nonblocking and must not reenter the catalog.

`AdaptiveMixedRegistry::try_resident_graph_lease(stream,cancelled)` must be
called by the inference owner after ordinary `before_graph`. It validates the
owner/device/stream, foreground admission and pressure/transition state;
requires exact baseline coverage for all registered layers; and retains the
baseline snapshot plus every currently active owned version and each layer's
epoch/device descriptor addresses. An existing speculation journal transaction
is compatible; an inspection freeze or already-committed transaction is not.
The method never sets `owner_freeze_`, rewinds journals, publishes or suppresses
publication. Normal preparation/publication can proceed at its existing
boundaries. The returned object's metadata is also charged to the existing
pinned pool, with no heap fallback.

The caller must retain the result through GPU completion. The destructor does
not synchronize or record an event. Releasing the object before completion is
not a valid execution proof. It is not a per-sequence precision history and
must not be retained as a replay-cache payload roster. Each future invocation
obtains a fresh proof; capture arena lifetimes remain separately required.

A production-sized baseline vector has7680 strong owners,122880 bytes at
16bytes/shared_ptr, plus control/object metadata. Registry-owned storage refs
and40 layer records add a fewKiB. `metadata_payload_bytes()` reports object and
vector capacity payload; allocator/control-block overhead is additionally
charged by the already-admitted pinned pool. Payload pages are not duplicated;
Group leases prevent worker eviction only until the invocation proof dies.

The new CPU fixture uses the actual catalog API and shared published-owner
collector. It verifies complete/healthy coverage, no-loader behavior for
missing groups, cancellation after partial acquisition, rejected coverage and
throwing callbacks, pressure/drain fallback, eviction blocked by live leases
and successful after release, shutdown lifetime, pinned vector/control storage,
real pinned-pool exhaustion with no retained refs, and a new publication/epoch
while an older invocation retains its previous owner. Publication is simulated
with the same collector used by the registry; full registry/GPU event lifetime
integration remains unqualified.

Validation performed: fixture compiled and passed under both C++20 andC++17;
registry memory implementation passed syntax-only compilation using existing
production flags under the shared lock. Expected pinned allocation-denial logs
were emitted by the deliberate exhaustion test. No GPU kernels or full native
build were run. The default runtime behavior remains unchanged because no call
site requests a proof yet.
