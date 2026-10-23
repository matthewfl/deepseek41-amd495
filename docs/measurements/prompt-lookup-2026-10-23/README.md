# Prompt-lookup proposal feasibility and CPU oracle screen

No production proposal path changed. This is CPU-only source review plus a
causal latest/longest ngram lookup scored against captured target token IDs.
The 65,672 prompt IDs are the actual native-rendered continuation prompt. The
old 128-token settings grid has exactly the same first 64 tokens as the newer
64-token wide-attention grid; all configurations within each grid match.

Lookup queries include the known pending seed. The index contains only
previously consumed history, so the selected occurrence is genuinely earlier.
The policy tries suffix lengths longest first and selects the most recent
matching occurrence, then copies at most q−1 already-seen following tokens.
It does not choose occurrences or proposals using the future target output.
Future output is used solely to score the accepted prefix. At the end of the
capture, the proposal cap respects the remaining output budget.

| Policy | Eligible positions / 63 (64-token stream) | Eligible / 127 (128-token stream) | q5 accepted candidate prefixes / offered (all eligible positions) | Pure lookup + AR fallback outputs/round, 64 / 128 |
| --- | ---: | ---: | ---: | ---: |
| Latest longest ngram 3–8 | 14 | 14 | 18 / 56 | 1.167 / 1.076 |
| Latest longest ngram 4–16 | 9 | 9 | 9 / 36 | 1.086 / 1.041 |

Pure lookup has much lower yield than MTP on this stream. A hybrid could retain
MTP on misses and save drafter/head work on hits, but coverage is limited.
At actual q2 MTP round starts in the 64-token grid, ngram 3–8 hits seven of 37
rounds. Lookup's accepted count is six versus MTP's five on those same starts;
lookup is no worse at each of the seven observed hits. These positions are
capture-specific, and choosing lookup would shift later round boundaries, so
this is not a complete hybrid throughput prediction. At q3 starts it hits six
of 31 rounds, with the same total seven accepted drafts as MTP but worse yield
at two individual hits.

Even granting an optimistic 20 ms of saved draft/head work at every one of
those seven q2 hits gives only 140 ms against approximately 5.1 seconds of
current 64-token decode: about 2.7% before lookup CPU work and context catch-up.
Twenty milliseconds is a deliberately generous hypothetical saving consistent
with the observed roughly 10-ms drafter plus up-to-10-ms full-width head, not
a measured per-hit saving or a universal time bound. There is no evidence here
that prompt lookup closes the 12-to-17 TPS gap. A copy-heavy workload might
behave differently; that was not measured.

## Bounded integration route if later justified

`DSparkSerialSession::Impl::numerical_round` already produces `draft_tok`, then
feeds it through the numerical target's verify/commit/cancel interface. An
internal deterministic proposal provider can supply `[pending_seed, ...ids]`
before noise embedding, drafter forward and Markov head. The existing exact
greedy verifier, rollback, stop/budget handling, accepted journal and feature
updates can remain shared. Gate the initial implementation to local text
strict-greedy mode; leave sampled and cluster paths on their current policy.

The request's paged slot already owns consumed prompt/generated token IDs.
A synchronous borrowed history span plus the pending seed avoids duplicating
64K tokens. A bounded reverse exact-match scan can avoid allocating a new large
index; a faster retained index would need explicit per-slot memory admission.
Never append tentative proposals to canonical slot history: existing accepted
commit handling remains authoritative.

The drafter's projected context cache contains projected **target features**,
not autoregressive candidate hidden states. Every lookup verification still
updates the request's accepted feature window. When MTP next runs,
`dspark_update_context_kv_cache` computes `committed - end_pos` and projects the
missing accepted feature columns. If the gap is at most the retained 128-row
window it updates incrementally. A longer gap triggers the existing bounded
full-window rebuild; it does not require reloading the model or resetting the
request. The usual drafter graph/window admission and synchronous owner scope
must still hold. New skipped-interval projection shapes may need qualification.

Current public `DSparkTargetSession::step` has no candidate-ID/history input,
so this is not a flag-only change. A narrow internal proposal callback or
request-owned provider is required. MTP width-cost/confidence calibration must
not silently learn lookup's much cheaper cost or different acceptance as if
it were MTP: keep those observations separate or skip MTP-controller updates
on lookup rounds. Record source, match length, proposed/accepted count and
catch-up work separately.

Before any performance claim, test alternating lookup-hit/MTP-miss rounds,
rejection at each prefix depth, gaps below/above 128 accepted tokens, slot
reuse, cancellation and budget cuts against independent q1 tokens, KV,
features and committed samples. Then run normal adaptive HTTP qualification.

`audit.py INPUT.json GRID_RESULTS.json OUTPUT.json` reproduces per-position
and pure-lookup simulation results with no GPU or model payload. `summary.json`
contains condensed results and artifact hashes; detailed per-position output
remains under `~/.cache/ds41-runs/linear17-q5/`.
