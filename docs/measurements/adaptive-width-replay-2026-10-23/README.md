# Adaptive-width convergence and cost confidence

CPU-only source audit and replay of the terminal, exact-output old64K width grid
`~/.cache/ds41-runs/decode17-wide-attention-grid/results.json`. No model, GPU,
compilation, threshold tuning or current-kernel speed claim. `replay.py` consumes
recorded widths, accepted prefixes and outer round times. Inner controller timing
is slightly narrower than recorded outer time; sample counts are exact and
replayed costs approximate. The decision replay nevertheless matches all60
observed nontrivial adaptive width choices (28 first-request,32 next-request).

## Actual convergence

The controller uses PrefixSurvival, not ReachedDepths. Seed costs remain the old
six-expert75/100/122/123ms curve for q2/3/4/5. Every adaptive observation measures
current complete round cost, so measured widths do adapt to current kernels.
Fixed-width runs return before observing and therefore do not calibrate costs.
A new server starts from the old shape, even after fixed-width qualification.

An unmeasured wider width is priced no higher than a trusted narrower width,
which actively encourages measuring it. The first adaptive request actually ran
q5 for rounds1–13 and trusted it at round8; it did not wait136 rounds for q5.
Thus17-period probes do not generally bound initial calibration.

| First adaptive request,29 rounds | q2 | q3 | q4 | q5 |
|---|---:|---:|---:|---:|
| Offered samples |8|2|5|13|
| First finite cost round |19|none|27|5|
| First trusted round |22|none|none|8|
| Live cost samples at end |4|0|1|9|

The next33-round request offered q2/q3/q4/q5 on18/10/4/0 rounds. Before the fix,
its one-sample q4 cost was imported as a16-sample trusted window. q5 was never
refreshed during that request; q3 became trusted at round24.

If a width gets only one periodic probe per17 rounds, probe rounds are
18,35,52,69,86,103,120,137. Four warmups end at69, first finite cost arrives86,
and four-live-sample trust arrives137. A128-output request (~60 rounds here)
can end before even the first useful timing. Periodic exploration only offers
one wider than the current argmax; it is not guaranteed to traverse every width.
An extended512-output adaptive/no-confidence run followed by a same-context
request would test calibration more credibly, but no fixed duration guarantees
all widths were measured: record the per-width histogram and actual counts.

## Uncertainty-preserving fix

`SpecWidthCostMemory` previously stored only floats; loading assigned every finite
cost16 samples for its own context or4 for a borrowed context. This promoted a
single observed timing into trusted evidence at a request boundary. The fix stores
the actual live-sample weight, capped16; loading caps it at the existing16/4 limits
without inventing evidence. Public explicit `set_measured_costs(costs,weight)`
calibration semantics and all thresholds/probes/defaults remain unchanged.

The CPU unit invariant uses trusted q2=100ms and one clamped q3=166.7ms sample:
q3 is intentionally still priced by its shape and selected before storage. An
old memory roundtrip falsely trusted that one high sample and changed selection
to q2. The fixed roundtrip keeps q3 until three more real samples complete the
four-sample trust floor. It checks own and borrowed context loads.

Teacher-forced replay feeds BOTH policies the original recorded feedback, rather
than inventing target outcomes after a different decision. The fix changes none
of the first request's choices; in the second it changes rounds6/7 from q4→q5
and round8 from q4→q2 under that fixed feedback. Those are scheduling differences,
not a valid counterfactual generation stream or TPS prediction.

## Measured old-width baseline

| Fixed width | Mean non-tail round ms, two repeats | Mean outputs/non-tail round |
|---|---:|---:|
|q2|138.51 /138.62|1.722|
|q3|169.62 /169.35|2.067|
|q4|201.37 /199.58|2.385|
|q5|247.02 /244.61|2.480|

Reported sustained TPS including tail/overhead was12.36(q2),12.12(q3),11.83(q4),
10.06(q5), averaged over the two repeats. Adaptive first request10.72TPS was
13.3% below that measured best fixed policy; next request12.28TPS was0.6% below.
They visit different round starts, so no per-position optimal-width oracle exists
in these records. Current split5/shortlist/arena costs differ; these numbers do
not project current TPS or establish17TPS.
