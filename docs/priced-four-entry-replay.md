# Four-entry replay cache with dedicated admission

This leaf prepares a four-entry HIP replay cache. It changes no target arithmetic,
proposal policy, or expert precision. Native compilation and maintained GPU
validation remain required before performance qualification.

The old ordinary opaque platform bound remains1GiB. Startup adds a separate
256MiB `opaque_replay` owner to every authenticated execution tier, exactly once.
The mandatory provider atomically books their1.25GiB sum, but retains immutable
disjoint ordinary/replay quotas. Replay permits cannot use ordinary capacity;
ordinary residual validation and workspace-profile qualification cannot count
replay capacity. No reservation is reported as physical storage or free credit.
The startup log prints both owners, and binding prints ordinary/replay/total.

Legacy provider constructors default to zero replay quota and deny replay,
regardless of unused ordinary capacity. Intentional replay fixtures explicitly
reserve256MiB in addition to their original128MiB ordinary test quota, within
a512MiB bank. The atomic booking checks addition overflow before reserving and
cannot orphan a partial reservation. A permit retains its provider, remains
single-use while live, and early context destruction poisons admission without
refunding either domain. The combined ticket retires only on successful final
context retirement after the permit is gone.

The backend permits four slots,8192 accepted HIP nodes per executable and32768
accepted HIP nodes in aggregate. Total signature capacity stays8MiB. Replacement
clears the selected executable before warming/capturing; extra metadata pressure
can retire other LRU entries without changing selected-slot identity. Pinned
metadata allocation failure can also evict optional LRU metadata and retry;
otherwise admission fails back to eager. No pinned metadata pool is expanded.
Range invalidation and arena retirement still conservatively clear all slots.

A limit caveat remains from the previous implementation: HIP graph node count
is queried after recording and before instantiation. Thus the accepted-executable
bounds are enforced, but a malformed supported graph can transiently record
more than8192 nodes before rejection. This leaf does not establish a strict
pre-query recording-node upper bound. The selected slot is already empty before
recording, so at most three existing executables coexist with the candidate.
The dedicated opaque reservation is conservative admission, not measurement of
HIP's actual private allocations. This caveat requires review before claiming a
hard transient bound or performing full qualification.

Validation performed: the new CPU provider bookkeeping/lifetime regression
passed100 repetitions; the existing mandatory-workspace bank test passed.
The new test covers atomic denial, sum overflow, legacy replay rejection,
disjoint quotas, single live permit, unchanged bank charge on permit release,
provider retention and fail-closed early teardown. No native build or GPU run
was performed by this agent for this leaf.

Pending coordinated fixtures: `ds41-workspace_replay_opaque`,
`ds41-gpu-eager-replay` and startup descriptor sizing. The GPU fixture now requires
four actual q2/q3 captures and bitexact changed-input replays, a fifth-owner LRU
eviction, all-four range invalidation, all-four arena retirement, and four7000-node
graphs while11.9MiB metadata is already held. It asserts actual HIP-node counts,
aggregate signature capacity and metadata capacity, retaining dynamic-codec
roster checks and existing null-proof/denied-arena lifetime cases.

## Integrated validation

The coordinated 32-thread native build passed at `e1eb2c8`; the retained
large-graph assertion was corrected for four entries at `5444b97`. The provider
quota test, existing bank test and prepared startup descriptor test all passed.
The maintained replay GPU fixture then passed four independent q2/q3 owners
with changed inputs, a fifth-owner LRU replacement, range and arena invalidation
of all four executables, and bitexact adaptive-codec outputs/journals.

Four 7,000-node graphs held 28,000 actual HIP nodes and 1,996,684 signature bytes.
Metadata use was 13,892,720 of 16,777,216 bytes while about 11.9 MB was already
held. Current nodes/signatures returned to zero at teardown. The two expected
fallbacks exercise deliberately missing/denied admission.

The actual paged DSpark session also passed with B2 and paired confidence,
including continuation, cancellation, isolated slots and once-only width/cost/
replay snapshots. Source review found no additional regression after the entry
constructor fix. The post-recording node-limit caveat above remains explicit;
normal qualification must check measured resources, zero swap and host memory.

Logs in `~/.cache/ds41-runs/`: `replay-four-priced-integrated-build-fixed.log`,
`ds41-workspace_replay_opaque-replay-four.log`,
`ds41-workspace_bank-replay-four.log`,
`ds41-prepared-dspark-descriptors-replay-four.log`,
`ds41-gpu-eager-replay-replay-four-fixed.log` and
`ds41-gpu-paged-dspark-session-replay-four.log`.

This validates correctness and admission, not throughput. A normal full-model
comparison against the previous paired B2 profile is the next measurement.
