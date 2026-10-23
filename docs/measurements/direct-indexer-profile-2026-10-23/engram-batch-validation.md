# Engram batching validation

Root integrated production commits f9bd269,3583a88 and test ee7a330.
`decode17-engram-batch-maintained.log` records native gathered-upload fixture
PASS (0.23s) and metadata preflight PASS (1.64s). No full-model speed improvement
has yet been measured for this change independently.

A fully active, same-slot chronological q1/2/3/5 cohort reads all q token rows
per table: two batches, replacing 2q serial batches. The actual Engram runtime
fixture compares every key byte and all history ring entries with serial
`prepare` over40 rounds per width, crossing history wraparound. It asserts two
reads for homogeneous cohorts and six for heterogeneous q3. Existing mixed-slot,
passive-lane, worker busy rejection, ownership retention and transport tests remain.

Worker start copies histories and token/position arrays. Batch hashing sees the
original context plus the complete consecutive token array; history advances only
after both table reads succeed. Only successful finish with matching context count
publishes histories. Failure (truncated source, q3) and cancellation/drain leave
caller's history bytes unchanged. Scratch/keys remain leased until worker drain.
After successful finish the usual gathered graph and outer speculation lifecycle
own rollback; batching adds no independent commit point. Prefix serialization
already includes the complete Engram history ring. The new fixture does not claim
a new full-engine rejection/rollback qualification.

Runtime and preflight both reserve fixed max_tokens5 reader scratch, including
replacement overlap/cache accounting. The table read checks count against max_rows;
worker start rejects lanes/context_count>5. Adaptive gathered admission already
rejects>5 before metadata work. Portable nonadaptive gathered execution may still
support16 rows through its old synchronous path; it does not create this worker.
A max1 reader passed by another caller safely uses the existing per-lane fallback.
No global gathered-width limit was reduced.

Fresh prior trace had6.163ms/round exposed consumer wait; batching raises at most
24 outstanding table-row reads to as many as120 (q5), within existing depth256,
and deduplicates across the cohort. It also reduces per-batch file registration
cycles. These are opportunities, not measured savings. No NVMe benchmark ran
during root's active full-model qualification.
