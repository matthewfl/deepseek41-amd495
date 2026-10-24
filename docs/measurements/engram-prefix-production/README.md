# Transaction-owned Engram overlap (source candidate)

This candidate enqueues the original allocated verifier graph's independent
prefix, joins the existing two-table worker, uploads its completed keys, then
executes the suffix. It does not split AR/prefill, add readers, or rerun target
math. The dependency cut is cached in the original graph owner. Its analysis
uses at most 65,544 bytes of stack scratch; no retained metadata owner is added.
Both complete scratch plans are checked before prefix mutation on the actual
owner backend, including stream 0, no concurrent events/capture, matching
admitted provider and arena mode. The fixed arena backing is allocated at the
entire admitted cap, so region-plan changes reuse addresses without growth.
Sizing remains two per-round walks initially; its CPU cost is unmeasured.

One typed resident lease survives prefix, worker wait and suffix completion.
Original gallocr allocations and tensor identities remain owned by the full
cached graph. Stack graph views contain only borrowed node-array headers;
GraphExec ownership uses the original tensor/scratch addresses. An exceptional
or failed-I/O path drains queued prefix work before releasing the lease; the
existing transaction owner then restores its bounded target rollback and
cancels observations. Fallback is allowed only before prefix submission.

The production test selector is `DS41_ENGRAM_PREFIX_TEST=1` in the existing
paged target executable, exposed as CTest `ds41-gpu-paged-engram-prefix`. It
creates real VMM groups copied from the exact encoded random target experts,
a resident catalog, and real two-table/24-column Engram I/O. Only layer 1
consumes Engram in the two-layer target; table 14 still performs its reads.
This preserves actual layer-0 KV/HC/journal writes before the cut. A completed
seed followed by truncating the real table forces cohort failure. q2/q3/q4/q5
success, cancellation and failure must all assert actual prefix submission,
then run existing state, retained-logit/feature and accepted-journal checks.
q1 must remain unsplit. The scaled mechanics fixture now uses the production dependency-cut helper.

Validation status: initial host graph syntax passed before the backend
preflight and real transaction fixture additions. These additions have not yet
been compiled or executed; the root profile currently owns the GPU/build lock.
No performance gain or real 64K prefix duration is claimed.
