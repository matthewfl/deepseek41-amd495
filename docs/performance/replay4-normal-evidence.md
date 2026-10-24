# Priced four-entry replay qualification: cold remains below target

Run `decode17-q3-seed-block2-confidence-replay4-normal-v1` completed on clean `5dfcf04`, from 2026-10-24T17:31:18.137604Z to 17:38:39.935619Z. Cold prefill **518.979874 TPS** and continued decode **17.944117 TPS** pass; cold decode **16.754838 TPS** fails 17. Functional/headline eligibility pass, but joint target remains false. Cold needs another 1.46% throughput increase. Do not promote defaults or notify completion.

Independent audit verifies all four current executable/library hashes, provenance agreement, GDB exit 0 and all request exits0. Ready/final process swap is zero. Strict exact indexer, fixed q_cap=3 with paired adaptive/confidence, checkpoint=5/effective=2, ratio 1, reference QAT=0/linear=1/input RMS=0 and normal expert publication remain. Environment is identical to the prior paired two-entry run. No SDK, perf, capture or extra diagnostic request is active. Actual HIP device0 uses blocking flags 4. Continued reuses65,663 cached tokens. Power artifact records balanced OS profile, powersave governor and balance_performance EPP, no policy changes performed; chassis state is unknown/user-preserved.

Startup explicitly prices ordinary opaque 1,073,741,824 bytes plus dedicated replay 268,435,456 bytes, total 1,342,177,280 inside the bank. The execution floor is 12,099,760,128 bytes; the bound provider bank is 12,799,676,416 bytes. No ordinary quota is relabeled as replay capacity or physical-free credit.

Actual replay resources prove the new capacity is used: peak **4 live executables**, **18,281 aggregate HIP nodes**, largest observed executable 5,077 nodes, and aggregate signature capacity peak 2,097,492 bytes. These fit the priced 32,768 aggregate/8,192 per-executable accepted-node bounds and 8 MiB signature limit; 18,281 exceeds the old 16,384 aggregate bound. The limit remains post-recording validation, not a universal pre-query transient bound.

| Snapshot counter delta | Warmup | Cold request | Continued request |
|---|---:|---:|---:|
| Captures |0|4|5|
| Replays |0|47|22|
| Warmups |0|6|7|
| Eligible graph calls |0|57|34|
| Missing-lease fallback increment |15|0|0|
| LRU signature evictions |0|2|7|
| LRU executable evictions |0|0|6|
| Range/arena/provider executable evictions |0|0|0|

Request snapshots include each request's prefill and decode, so these are not decode-only counts. All 15 missing-resident-lease fallbacks are already present at the warmup snapshot, with no increase in either timed request. Their precise lease-denial guard is not logged. Earlier runs lack warmup snapshots; this is observed warmup-only ineligibility, not proof it was historically expected. Sticky `last_fallback=missing_resident_lease` therefore does not indicate ongoing timed fallback.

Terminal totals are 9 captures, 69 replays, 13 warmups and 15 fallbacks. After the final request snapshot, cleanup adds 4 signature/3 executable range invalidations. Arena eviction counts remain zero even though sticky `last_eviction=arena_retired` is printed after an empty clear. Occupied signatures and actual executable destruction must remain distinct.

Actual draft forwards are 3 warmup/56 cold/25 continued. Seed reuse is 3/3 warmup and 81/81 main, with no mismatch/failure/cancellation. Timed owner snapshot records 39 publications,38 hot versions/733,224,960 optional physical bytes, zero load failures and all native-replacement counters zero. Ready owner snapshot is invalid, so no ready-to-timed publication delta is asserted.

Selected verified widths are now directly logged: cold q2=18/q3=38; continued q1=1/q2=3/q3=21. Logged controller cost EMAs are q2=119.422050/q3=139.920792ms after cold, and q2=121.048790/q3=141.592072ms after continuation. They are persisted controller estimates from successful step wall timings, not independent per-width benchmark means or kernel times.

Compared with the prior paired two-entry run, cold output yield improves from 127/59 rounds to 127/56; continued falls from 63/24 to 63/25. Round wall means change about 136.26→135.41ms cold and 141.42→140.60ms continued. Lower warm/capture churn is real, but changed width choices, acceptance, I/O and hot roster prevent isolated end-to-end attribution. No remaining joint qualification is claimed.
