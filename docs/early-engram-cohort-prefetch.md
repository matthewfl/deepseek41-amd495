# Earlier exact proposal-cohort Engram reads

The existing seed-read-ahead option now also starts the complete selected
proposal cohort immediately after the head, confidence selection and output
budget clipping finalize its token IDs. This precedes target round reservation,
rollback snapshot, target embedding and gathered graph/input-owner selection.
The previous late-start path remains the fallback. No proposal, target math,
verification width, graph shape, or cache signature changes.

The existing serialized worker and admitted reader handle both jobs. One
runtime owner retains disjoint key spans for one seed and up to five cohort
rows per table. Its reader is sized for five rows. Startup reserves this exact
larger layout once; runtime uses the same layout, with no new thread, hidden
buffer, default-on option, or borrowed workspace. Seed keys are consumed before
the suffix job starts, but remain in a disjoint span so zeroing cohort output
cannot overwrite them.

Reuse requires exact runtime pointer, full selected-slot history snapshot,
slot identity, position, q and every token ID. The worker privately hashes in
chronological order with a canonical one-slot history copy; external slot
identity is checked separately. Successful finish copies the key payload and
publishes only that selected slot's history at the existing consumer boundary,
after independent maps/hash inputs succeed. Mismatch drains and uses the old
complete read. Cancellation and early-return drains publish no history; payload
and reader owners remain live until worker completion. Failures return through
the existing target cancellation/rollback path. Other slots are never restored
from an old prefetch snapshot.

## Timing interpretation

Seed join now happens during head-side prefetch. Its aggregate blocking time
is reported separately as `cohort_seed_join_wait_us` in the seed summary.
It is not added again to the full-set consumer-wait accumulator: subtracting
that earlier wait from `full_graph_set_us` would be incorrect. Actual read time
for seed and cohort is still accumulated once on successful cohort consumption.
Existing `engram_wait_us` measures the remaining full-set consumer wait. Head
and learned width-cost timers can include/move the early join and setup work;
request wall time remains authoritative. `cohort_started` and `cohort_reused`
prove execution/reuse without per-round logging or profiler callbacks.

A source-level opportunity is not a measured2ms improvement. The latest normal
cold run exposed2.503ms/round Engram wait, but the newly overlappable checkpoint/
embedding/graph-selection interval is unmeasured. Already-overlapped map setup
was about0.544ms. Actual captured cold late reads measured about2.24ms in the
separate I/O screen; synthetic setup overlap cannot establish serving savings.

## Validation

Serial syntax checks passed for graph, speculation, paged bridge, public session
fixture and gathered-upload-retention fixture using native compiler definitions.
No GPU run or shared native build was performed for this source leaf.

Pending coordinated maintained tests: `ds41-gpu-gathered_upload_retention` and
`ds41-gpu-paged-dspark-session`. The real tiny-file worker fixture adds q1–5
byte-identical cohort/history comparisons at positions3 and63 (ring wrap),
token/history/position/slot mismatch
rejection, mismatch-to-late fallback, cancellation, failed-read no-publication
checks, and a diagnostic
comparison using a synthetic independent3ms setup interval. Existing seed and
suffix failure tests, output lifetime and public target rollback/journal checks
remain. The setup timing is a mechanics check, not a production forecast.

## Integrated validation

The native server and three maintained fixtures built with 32 threads at
`231ee85`. The gathered upload fixture passed exact q1–5 cohort bytes and
history at normal and wrapped positions, mismatch-to-late fallback, cancellation,
and failed-read no-publication checks. Its synthetic 3 ms setup case reduced
exposed wait from 150 us to 0 us; that is an overlap mechanics check on tiny files,
not a measured full-model gain. The paired B2 paged DSpark GPU fixture and
prepared descriptor fixture also exited 0, including continuation, cancellation,
rollback and once-only request telemetry.

Logs: `~/.cache/ds41-runs/engram-early-integrated-build.log`,
`engram-early-gathered-fixture.log`, `engram-early-paged-session-fixture.log`,
and `engram-early-descriptors-fixture.log`. Full 64K qualification remains required.
