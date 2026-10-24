# Optional route-share frequency policy

`LUCE_DS41_NORMALIZE_ROUTE_FREQUENCY=1` selects a process/registry-fixed,
default-off experimental ranking policy. No capacity, precision format,
publication, journal commit or quality/load-error calculation changes.

Source establishes asymmetric observation sizes: `commit_prefill_chunk` requests
a snapshot at every committed chunk, while `commit_owner_freeze_journal` requests
one across each16 committed-row boundary. Current qualification's execution plan
admits4096-row prefill chunks. Existing code updates `frequency=.8*frequency+delta`
using raw expert route counts, giving a4096-row cohort256times the new evidence
mass of a16-row cohort. Snapshot completion/consumption is asynchronous; existing
logs do not record every consumed cohort. Thus these are source-derived window
sizes, **not a claim that an actual request consumed exactly16 prefill windows**.
Existing expert-route captures contain only q-wide selected expert IDs, not
cumulative journal snapshots. HTTP owner snapshots may also be stale between
publications (an earlier run reports owner.steps45075 at target position65536).

For scale, stationary six-route4096-row cohorts total24,576 routes per layer.
After16 such updates the legacy EMA holds approximately119,421 route units.
Eight subsequent16-row observations retain approximately20,035 units of that
history while adding399 units of decode history:98% old mass. Even one4096-row
observation followed by eight16-row windows leaves approximately91% old mass.
This example quantifies the units mismatch; it does not measure the online
roster's quality, acceptance, or achieved coverage.

The optional path first sums **observed nonnegative route deltas per layer**, in
double precision so summing UINT64 counts cannot overflow. It then uses
`frequency=.8*frequency+expert_delta/layer_observed_routes`. These frequencies
are uniformly scaled share EMAs (layer sum tends5, individual range[0,5]),
not probabilities summing1. Existing dimensionless error/load multipliers and
1.2x score-ratio hysteresis are unchanged; candidate raw delta>=2 remains required.
Layers with equal route distributions but different observed counts have equal
scores. This intentionally compares conditional expert shares across layers:
additional routes in one layer do not mechanically increase that layer's rank.
No wall time, token position, hardcoded top6 count, or request-length estimate
enters the denominator. A layer with no observed routes keeps its old scores;
an expert with zero observations decays only when its layer has a positive cohort.

If **any** cumulative expert counter decreases, the whole layer's current cohort
is treated as untrustworthy: update all counter baselines but preserve its EMA,
recency and new-candidate eligibility. This avoids normalizing a mixture of old
and new journal epochs or inventing a reset's visible count as a fresh delta.
Raw lifetime/window telemetry retains its existing counter-delta interpretation.
Absent layers are never visited. Existing group-reclamation and hot-victim
ranking also consume this frequency, so opt-in qualification must check their
behavior; default-off policy remains byte-for-byte arithmetic unchanged.

CPU helper tests execute cohort-scale invariance (1x/256x and differing layer
route counts), prefill-to-decode rank adaptation, empty vs zero-expert windows,
reset guards, wide UINT64 sums,100,000 bounded finite updates, and unchanged
quality/load factor scores. Tiny single-thread standalone compilation/test passes.
No production binary rebuild, GPU or file-payload screen ran during the live
seed qualification. Native integration and real coverage/acceptance remain to
be measured before any default promotion.

## Integrated validation

Root integrated the policy as`beabb96`, qualifier/provenance controls as`ec51e26`
and actual registry assertions as`b5a7f9b`/`5c58755`. The full server build,
route-frequency CPU test, receipt CPU test, and all six actual GPU registry
cases passed. Separate registry lifetimes run normalization OFF and ON; real
journal counts250/750 become exactly.25/.75 only in normalized mode. Empty
windows preserve that state. Success, held-lease retirement and both severe
pressure cancellation cases retain the same physical ceiling in both modes.
Logs: `~/.cache/ds41-runs/normalized-frequency-build-final.log` and
`normalized-frequency-registry.log`. Full-serving quality/throughput impact
remains unverified; the next qualification enables normalization and same-cap
replacement together, retaining exact seed reads and strict target verification.
