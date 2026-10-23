# One-load speculation settings comparison

`ds41-bench-spec-settings` loads the real paged serving backend once and uses
its public `SeqEngine` prefix-store and scheduler-step APIs. It is an offline
comparison, not an HTTP throughput qualification or a new serving interface.

Build the optional benchmark target in an isolated build, serializing with the
shared GPU/package-power lock and limiting parallelism to 32. Execute under the
same lock, with the normal serving executor environment (including prepared
expert paths, binary vocabulary choice and corrected drafter arithmetic).
The executable takes four positional arguments:

```text
ds41-bench-spec-settings MODEL.gguf DRAFT.gguf INPUT.json OUTPUT.json
```

Generate input from an existing HTTP result without model payload loading:

```text
ds41-prepare-spec-input MODEL.gguf HTTP_RESULTS.json INPUT.json
```

This CPU helper invokes the native server renderer and metadata-only GGUF
Tokenizer for `cold64k` and `continued64k`, checks both token counts against
HTTP, and requires that all 65536 cold IDs exactly prefix the continuation.

Input uses exact tokenizer-produced IDs, avoiding chat-template differences:

```json
{"tokens":[1,2,3,4,5],"prefix_tokens":4,"outputs":128,"repeats":2}
```

For the intended comparison set `prefix_tokens` to 65536 and provide the full
continuation prompt, including at least one token after that prefix. No EOS
policy is applied: every case emits the requested bounded count. The configured
context is 73728, internal prefill chunk 8192 and slots two, with one live case.
The prefill mode is Dense, matching the existing HTTP qualification recipe.
`fused_decode` stays false: V4.1 rejects that legacy switch, while paged
attention already selects monolithic execution. F16 fused-verifier KV stays at
its false default, pool tokens zero selects automatic sizing, optional routing
and placement paths stay empty as in the existing qualification command.
Normal executor environment supplies CPU thread policy and prepared paths;
HTTP prefix-cache policy, disk cache and tokenizer are not backend config fields.

Startup enables map buckets for the worst-case metadata admission envelope.
Each quiescent case then selects exact-size or bucketed maps explicitly. Their
separate topology keys prevent stale cross-policy graph reuse. The first fixed3
exact-map token stream is the numerical reference for the bucketed cases.

The capture request computes the full prompt and saves a checkpoint at the
specified cut. It emits two warmup tokens and retires. Every measured case then
restores the same independent checkpoint and computes the identical suffix.
Target KV, recurrent state and feature tail are restored by the serving prefix
protocol; retirement resets the slot's MTP session. Existing width environment
variables change only between those quiescent requests. Measurements alternate
fixed3-exact-maps/fixed3-buckets/fixed4-buckets/fixed5-buckets/adaptive5-no-confidence-buckets, reversing order on odd repeats.
The shared controller's context-banded measured cost memory remains alive as in
serving; each request gets fresh acceptance state. Consequently the first
adaptive case includes controller cost exploration, and repeated cases can use
learned costs. Report both repeats rather than silently dropping the first.

The tool forces existing `LUCE_DS41_AUTOPROMOTE=0` for comparison only, keeps
sample collection enabled, and sets strict greedy acceptance ratio to 1. It
retains normal routing/sample collection and does not disable adaptive expert
ownership. Final owner `published` and `compact_published` counters must both
remain zero. Ordinary HTTP qualification must separately run with normal
publications enabled.

Each round records elapsed seconds, returned outputs, accepted and proposed
speculative positions. Sustained TPS excludes the first output from prefill;
restore/suffix time is recorded separately. Full token IDs are compared against
the first fixed3 case. Changed token streams or any published versions mark
`valid_comparison=false` and exit nonzero. This detects a mismatch; it does not
by itself prove broad model quality. Report is saved after each completed case,
then finalized with backend metrics and validity. Runtime failures exit nonzero.

The implementation passed a compile-command-matched host syntax check. It has
not yet been linked or executed with a full model; prefix admission/capture,
restoration, wide width admission and strict stream equivalence must be checked
on the first real run. No full-model load was performed to develop the harness.

Final reporting distinguishes a completed token/timing comparison from verified
publication counters. `serving_metrics_json()` exposes the registry's cached
owner snapshot only after the serialized owner publishes that snapshot (for
example at an idle-maintenance boundary or a version publication). This native
harness has no HTTP idle-owner loop, so a missing `owner` with
`owner_snapshot_valid=false` can occur even with a correctly attached adaptive
runtime. The benchmark does not trigger idle GPU work to manufacture telemetry.

Completed cases and raw final backend metrics are saved before validation.
Missing/malformed owner counters yield `publications_unchanged=null`, explicit
`publication_verification=unavailable_owner_snapshot`, and exit 2. Token/timing
validity is reported separately; full `valid_comparison` stays false until zero
publications can actually be verified. Nonzero counters or a token mismatch
exit 1; a completed matching comparison with observed zero counters exits 0.
Every result remains `headline_eligible=false`: normal HTTP qualification with
adaptive publication enabled is a separate measurement.

Current-kernel convergence comparison (same input token array and prefix): set
`outputs` to 512 and `repeats` to 1, and select named modes, for example:

```json
{"outputs":512,"repeats":1,"modes":["fixed3-buckets-head1",
 "fixed2-buckets-head1","fixed4-buckets-head1",
 "fixed5-buckets-head1","adaptive5-buckets-head1"]}
```

Retain `tokens` and `prefix_tokens` from the existing prepared input. The first
mode remains the strict token reference. Every request restores that same prefix;
all complete output token arrays must equal the reference. `adaptive5-buckets-head1`
is explicitly confidence **off**. Optional named confidence-on modes are
`adaptive5-confidence-buckets-head1` and `adaptive3-confidence-buckets-head1`;
the original default mode list is unchanged. Duplicate/unknown mode names fail
before model initialization. Startup admits maximum width5; per-case settings
change only after retirement. The global stream head-group setting stays at two
for prefill; only the paged override follows the selected mode. Any selected
named mode may be the first reference; the default list retains its legacy
`fixed3-exact-maps` reference. Use one attention scheduling policy throughout a
width comparison: changing head grouping can alter floating-point reductions
and tip a near-tied greedy decision, confounding later width/acceptance rates.
A nonlegacy reference records `tokens_equal_first_fixed3=null`; the authoritative
fields are `reference_mode` and `tokens_equal_reference`.

Inherit the current serving executor environment, notably split5,
`LUCE_DS41_DRAFT_VOCAB_CANDIDATES=1024`, and the admitted arena flags; this tool
does not silently pick their values. Reports record startup and per-case
LUCE/GGML/DS41 environment, explicit selected settings, input SHA256 and executable
SHA256. It does not reread/hash checkpoint payloads; supplied model/draft paths
identify those artifacts. Comparison freezes autopromotion and keeps collection
on, so it remains ineligible for normal HTTP headline qualification. Missing
owner counters remain unknown, never zero. Cost-memory learning across requests
is intentionally retained; request ordering/repeat index is recorded.
