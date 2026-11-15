# Adaptive FP4 prefill performance investigation

Goal: exceed 500 uncached prefill tokens/s while more than 50% of routed expert selections use native FP4, on sequences through 128K context. Measure the two properties over the same prefill interval; a historical whole-session precision share is insufficient.

## Initial evidence — 15 November 2026

The preceding Pi-10 qualification reached 56.44% FP4 over prefill/decode/verification combined, but completed-response prefill averaged only 26.9 tokens/s by prefill duration. This is not proof of prefill-only FP4 coverage or the new throughput goal.

The actual server journal shows 128-row bulk chunks despite a 2048-row configuration. Workspace growth to 16K, 32K and 40K history retained 128 rows. Code inspection found that `ds41_workspace_preferred_rows` capped new bulk sizing at the initially admitted row count. An initial 128-row admission therefore remained a throughput ceiling even after adaptive replacement freed original expert storage.

The correction requests configured rows for new bulk sizing, preserving current rows for decode-only growth and the image policy. It does not bypass sizing proofs, physical memory admission, execution fencing or pressure limits. A model-free regression asserts recovery when both startup and current rows are 128; it failed on old policy and passes with the correction. Live throughput qualification is pending. Existing preferred-profile timeout fallback remains in place.

Artifacts: `state/qualification/prefill-fp4-20261115/`. The fresh 8192-token isolated baseline against the old running process completed in 140.415 seconds: **58.34 prefill tokens/s**, with no prefix reuse. It still used 128-row chunks. No exact request-wide FP4 share is claimed for that baseline because its counter recorder was not started before the request. The corrected binary has been built and the idle service restarted; it is loading its cold resident baseline. Restart discards prepared replacement tiers, so early post-restart precision is not directly comparable to the warmed Pi run.

## Paired speed/precision qualification

`tools/qualify_prefill_precision.py --context-tokens 8192 --output NEW_DIRECTORY` records initial/final exact committed expert counters, metrics, prompt, request timing and assessment. It requires an otherwise idle server, inserts a fresh prompt nonce, and rejects cached-prefix or speculative results. Two generated tokens can account for at most 480 expert selections (40 layers × 6 routes × 2); subtracting that maximum from the native numerator, while retaining the full denominator, gives a conservative prefill-only FP4 lower bound. Both >500 TPS and >50% lower-bound coverage must pass in the same interval. An asynchronous journal tail must stabilize before final accounting. This check does not establish general quality equivalence. Four CPU harness regressions cover threshold/decode contamination and invalid samples.
