# Adaptive FP4 prefill performance investigation

Goal: exceed 500 uncached prefill tokens/s while more than 50% of routed expert selections use native FP4, on sequences through 128K context. Measure the two properties over the same prefill interval; a historical whole-session precision share is insufficient.

## Initial evidence — 15 November 2026

The preceding Pi-10 qualification reached 56.44% FP4 over prefill/decode/verification combined, but completed-response prefill averaged only 26.9 tokens/s by prefill duration. This is not proof of prefill-only FP4 coverage or the new throughput goal.

The actual server journal shows 128-row bulk chunks despite a 2048-row configuration. Workspace growth to 16K, 32K and 40K history retained 128 rows. Code inspection found that `ds41_workspace_preferred_rows` capped new bulk sizing at the initially admitted row count. An initial 128-row admission therefore remained a throughput ceiling even after adaptive replacement freed original expert storage.

The correction requests configured rows for new bulk sizing, preserving current rows for decode-only growth and the image policy. It does not bypass sizing proofs, physical memory admission, execution fencing or pressure limits. A model-free regression asserts recovery when both startup and current rows are 128; it failed on old policy and passes with the correction. Live throughput qualification is pending. Existing preferred-profile timeout fallback remains in place.

Artifacts: `state/qualification/prefill-fp4-20261115/`. A fresh 8192-token request against the original live process is the first isolated baseline; its completion and counters must be inspected before deployment. No result is claimed from merely starting that request.
