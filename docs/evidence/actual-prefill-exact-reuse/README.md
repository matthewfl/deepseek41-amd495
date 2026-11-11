# Exact expert-work reuse in a retained real-input snapshot

CPU-only analysis, no GPU run or implementation. This examines one actual
four-member8192-row prefill snapshot at layer8/position2048. It is not a full
128K census, a current adaptive-version replay or a quality evaluation.

The maintained analyzer independently validates all expert IDs/ranges and
per-token uniqueness, format4/16 entries, bounds/counts against the manifest,
and exact BIG/SMALL descriptor lists including sentinel tails. All source
files are fully hashed before and after. The captured weights are absent and
process-local pointer addresses are never dereferenced.

## Exact opportunities checked

| Candidate deletion or reuse | Result |
| --- | --- |
| Expert routes with exactly zero routing coefficient |0of49,152|
| Repeated complete compact-BF16 input rows |0of8192|
| Repeated complete native-FP8-restored BF16 input rows |0of8192|
| Complete zero compact/native input rows |0/0|

Thus an exact-zero filter or full-row expert-output memoization has no work to
remove in this sample. Distinct complete rows do not rule out useful approximate
similarity, repeated partial tiles, linear dependencies or other layers/inputs.
Any memoization would additionally need the exact leased expert version and,
for native route-weight-before-quantization semantics, its routing dependence.
These counts do not justify building that cache now.

## Approximate pruning is a separate question

Routing coefficients sum to approximately1.5 per token. Normalize by each
row's actual sum when comparing retained/dropped coefficient mass:

| Weakest expert routes hypothetically dropped | Route work removed | Median routing mass removed | Minimum / maximum mass removed |
| --- | ---: | ---: | ---: |
| 1of6 | 16.67% | 13.41% | 6.01% / 16.34% |
| 2of6 | 33.33% | 27.58% | 14.00% / 32.75% |
| 3of6 | 50.00% | 42.78% | 21.69% / 49.40% |

The smallest single routing fraction is6.01%; there is no nonzero route below
5% normalized mass in this sample. Removing half the routes removes a median
42.78% coefficient mass. The JSON also reports all five counterfactual drop
counts and issued16-row arithmetic, without applying any change to inference.
No renormalization is performed or implicitly assumed.

**Coefficient mass is not output error or token quality.** Expert output norms
and directions differ and can reinforce or cancel. These figures cannot predict
KL, token agreement, downstream attention or semantic task quality. They show
that a cheap negligible-weight shortcut is unsupported here, rather than proving
that approximate expert pruning must fail a separately defined quality target.

## Decision

Preserve all six expert contributions and current activation precision.
The user has been asked whether separately reported approximate work-reduction
experiments belong in scope; no response is assumed and no such runtime change
has been made. Exact-engine work continues independently of that clarification.
This census does not establish a new bottleneck percentage, server speedup or
hardware limit. The last qualified untraced baseline remains569.632TPS and the
1000TPS goal is unmet.

Reproduce with `bench/analyze_prefill_exact_reuse.py SNAPSHOT --output NEW.json`.
Snapshot: `~/.cache/ds41-runs/actual-prefill-roster-v1/snapshot/layer8-position2048/`.
The script reads only saved metadata/activation files, requires a new output,
and never executes model or GPU code. Hash pins and all validation details are
retained in `census.json`; activation payloads are not committed.
