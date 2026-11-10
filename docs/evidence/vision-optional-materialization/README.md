# Vision materialization retires optional payload before baseline reclaim

Previously the vision handoff paused promotion but did not evict existing hot
payload. Its shared MTP admission routine rejected a measured deficit whenever
optional physical bytes remained, even if those bytes could be retired safely.

Only `prepare_optional_materialization()` changes. An already fitting request
preserves all hot versions. A deficit closes unpublished upgrade ownership,
fences the device and processes low-use active descriptors through the existing
`install()` publication/epoch/quality guards. Native overlays are removed first,
retaining preferred compact fallback. If still necessary, the existing compact
to baseline eviction policy is used. Completion events enter `collect()`, and
Storage unregistration/free remains on the worker release queue.

The owner polls fresh Linux physical telemetry and the optional physical budget.
Descriptor changes, queueing a release, and booked-byte refunds grant no admission
credit. Once optional physical bytes are zero, the original baseline reclaim
routine is permitted. All work is bounded by a 10-second deadline. Retained graph
or quality leases, refused publications or irreclaimable memory cause a bounded
failure; no pointer is freed through a live lease. MTP admission, host guard,
workspace promise and future draft reservation are unchanged.

Validation: the focused CPU policy test covers optional-first ordering, no credit
for pending releases or refunds without a fresh physical sample, preservation of
remaining hot bytes once the deficit is gone, and baseline reclaim only after
physical optional drain. The edited registry translation unit passes syntax
checking with the existing HIP build's compiler flags, redirected to this private
worktree and `-fsyntax-only`. No main build files, GPU or model runs were touched.
Hardware/event/lease behavior still requires the parent integration qualification.
