Exact-count bulk FFN replay
==========================

This fixture mode consumes one serial-layerN.json from the bounded serial bulk
histogram diagnostic. It reconstructs exact per-expert route counts and preserves
formats1/4/16. It does not recover real token co-occurrence, routing weights,
hidden states, model weights or activation semantics.

CPU-only validation target: ds41-exact-route-replay. Tests cover250 randomized
feasible histograms, deterministic round trips,4096/8192-row uniform and skewed
cases, saturated experts/unused experts, invalid degrees/totals/formats/types,
and duplicate/out-of-range reconstructed route IDs.

In an explicitly coordinated GPU window, using a4096-row capture:

    DS41_BULK_PROFILE_TEST=1 DS41_BULK_INDEPENDENT_PAYLOADS=1 \
      DS41_BULK_REPLAY_HISTOGRAM=/path/to/serial-layer15.json \
      build/fast-server/ds41-gpu-bulk-ffn 5120 2304 4096 65

The histogram token count must exactly match the CLI rows, and expert count
must match the384-expert independent profile fixture. Segment mode and the old
DS41_BULK_REPLAY_COUNTS sampling mode are mutually incompatible. The old mode
remains available but only approximates weighted marginals. This mode does not
scale a4K capture to8K and label it exact; capture8K separately for that claim.

Input JSON is bounded to64KiB. Parse, dimensional/format/total validation,
Havel-Hakimi allocation and independent exact-count/distinctness checks all
complete before backend initialization. Every token has degree six. The
necessary/sufficient marginal constraints for these uniform token degrees are
sum(counts)=6*T and0<=count[e]<=T, with at least six experts. A deterministic
max-heap selects six largest residual counts per token, postponing reinsertion
until all six are chosen. Expert ID resolves ties deterministically.

All six synthetic routes carry weight1/6. The existing same-policy BF16 batch
reference and post-compute unchanged-route check remain active. Independent
payloads, synthetic numerical tests and standalone allocation are retained;
this is not a production single-copy residency test. CPU/syntax validation
does not qualify actual GPU replay or claim a throughput gain.
