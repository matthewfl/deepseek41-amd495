# Rank of official greedy tokens in native logits

2026-10-20. CPU-only analysis of the preserved52f0d2a actual incremental baseline, not the currently changing adaptive roster. Every saved candidate logit checksum is checked against its original complete comparison record, and every reference logit against the official teacher manifest. The later32b188f live baseline reproduces the same aggregate distribution metrics, but does not retain full logits; these ranks are explicitly from the preserved52f0d2a vectors.

Rank is1plus the number of strictly greater native logits over all129,280 vocabulary entries. Ties are reported separately (none at these five gold logits). Gold means the official checkpoint's greedy token, not an independently correct answer.

| Case / step | Official token | Native winner | Official token rank in native | Official probability | Native probability of official token |
| --- | --- | --- | ---: | ---: | ---: |
| arithmetic /3 | space + two newlines | space |196|18.0013%|0.01478%|
| factual /2 | EOS | ` The` |19|31.3654%|0.43902%|
| instruction /0 | ` chat` | ` ...` |58|24.5308%|0.07322%|
| instruction /2 | ` What` | ` Now` |8|18.1027%|4.83934%|
| factual /3 — **after EOS** | `:` | ` public` |1,683|42.5108%|0.002583%|

The original exporter generated four positions even after EOS, so factual/3 is not a serving-like continuation and must not inflate a normal generation-quality conclusion. The original16-position artifacts remain unchanged. Through and including the EOS decision, there are15positions,11top1matches(73.3%) and four mismatches at ranks8,19,58,196. There are13/15reference winners within native rank20,14/15within100. None of the mismatches is merely rank2. The196case is whitespace, illustrating why rank is still not task correctness; rank19is a genuine stop-versus-continue difference.

The distribution shifts are appreciable. This complements the separate12-task native answer screen(10pass/2fail), not an answer-accuracy estimate or a claim that quantization alone causes every difference. Dense/attention/KV rounding also differs from official inference.

`tools/rank_reference_tokens.py` generates records/native-incremental-52f0d2a-token-ranks.json, including token IDs/text, probabilities, gaps, ties, checksums and original versus EOS-filtered groups. `distribution_metrics` now includes gold-token ranks, ties, gaps and mean reciprocal rank for future comparisons. The teacher exporter now stops after its EOS decision, preventing new post-EOS rows. Analytical rank2/rank500/tie tests and the five existing sequence-comparison CPU tests pass.

An EOS-bounded derived teacher is now saved under cache/quality/native-sequences-through-eos-20261020, with parent hash and explicit removed-position11 provenance (no new model execution). Its manifest SHA256 is9c03bd6e1fd0c243eec4b00012b95b11dca5aacc46f43a94fd5a5a6af7a28d67. The actual production pinned teacher/journal fixture passes all15rows and physical lock/refund checks. Future live sentinel launches should use this artifact; the historical16-position assessment remains unchanged.
