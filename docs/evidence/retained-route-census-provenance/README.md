# Retained route census: actual cohort case without another model run

The existing four128k-reuse-diagnostic-v1 corpus contains 85 valid route histograms. Its corrected analysis covers all 85 expected selected-band/layer keys: 20 at position 65,536, 25 at 126,976 and 40 at 129,024. The other 35 possible keys are excluded by causal pruning, not missing observations. This is a selected corpus, not a census of all 1,305 bulk operators or of current selector-profile execution.

Nominate `route-histograms/band126976-layer0.json` for the bounded current-kernel fixture. Its SHA256 is `0f8ad5f3a2fd986d41689bbb2e802eb7409ad295763f7b1ff6028cbbbf646b84`. It explicitly records four members of 2,048 rows each, positions 126,976 and packed offsets 0 / 2,048 / 4,096 / 6,144: 8,192 tokens and 49,152 routes. It avoids deep-layer pruned rows and the final band's 2,047-row members.

|Actual historical class|Leased experts|Active experts|Useful routes|BIG descriptors|SMALL descriptors|16-row padded routes|
|---|---:|---:|---:|---:|---:|---:|
|Native format 4|8|8|9,751|80|0|9,808|
|Compact format 16|376|279|39,401|352|108|41,680|

Compact BIG comprises 171 experts and 35,668 useful routes, with 36,912 WMMA-padded route rows. Compact SMALL has 108 experts and 3,733 routes, with 4,768 padded rows. Overall 16-row padding is 51,488 / 49,152 = 1.04753; compact padding is 1.05784. BN descriptor capacity/staging padding is a different quantity and cannot be counted as fully executed WMMA. These counts characterize the retained roster, not physical DDR traffic or removable runtime.

Provenance: histogram run source is 79ad79da0d118fb656c91ebb1f8d021f82435032, server hash 2e29a53d… and HIP DSO 359696d0…. Current selector bank is server 17e17412… / HIP d42af260…. Exact four prompt JSON files match the current v4 profile, and capacity / chunk / concurrency / native-only policy match. The histogram helper and bulk-layout header are byte-identical between that source and current main; their full hashes and both runtime receipts are attached. Different execution epochs, weights and intermediate arithmetic forbid labeling this a current v4 route census or joining it to current per-stage times.

Existing extraction is already cheap and owner-safe: `prefill_route_histogram.h` reads only 385 int32 bounds plus 384 format bytes (1,924 bytes) after backend synchronization, while the graph and shared expert lease remain alive. It verifies that no admitted tail node overwrites bounds, claims each band/layer once and records epoch, member offsets, threshold, counts and actual formats. The stager call is immediately after synchronized packed compute, before member/graph/lease retirement. No new kernel or full scratch-retention owner is needed. Its selected bands are fixed in source, so an ordinary short 16K request would not produce these late files.

For the next bounded discriminator, replay this retained global histogram and format assignment in the existing standalone current-bank FFN fixture with synthetic inputs, then compare equal-route-count control under the same definitions. Per-token expert IDs, per-member expert distributions, routing-weight zeros and original activations are absent: a reconstructed fixture must disclose those limits and cannot claim exact original request replay. This uses existing metadata and needs no model launch. Worker has the nominated file and class counts; no new histogram capture or historical timing extrapolation is proposed.
