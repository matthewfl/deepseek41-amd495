# Actual-roster layout and store discriminator

Both bounded GDB runs exited normally; all GPU jobs were serialized with the shared lock. No model startup, production dispatch, power, precision or admission change. Sources are `bench/actual_sorted_ffn.inc` and `bench/down_store_only.inc`; commands, raw logs and counters are retained alongside this document.

The sorted-layout control uses actual captured layer8 inputs/routes and prepared-GGUF baseline weights, not authenticated captured selected payloads. It keeps original GU/down geometries, reorders hidden and routed storage only, and adds a 192KiB inverse map. Full 113,246,208 hidden BF16 words and 41,943,040 final F32 words match bitwise after row mapping. CPU weight spot decoding also passes. Shared contribution is zero in both arms. Host inverse construction/upload is excluded: this is an optimistic layout control, not production qualification.

|Stage|Original median ms|Sorted median ms|
|---|---:|---:|
|GU|140.168|141.997|
|Down|88.605|88.461|
|Combine|10.091|10.988|
|Whole routed FFN|239.397|235.785|

Four alternating windows overlap substantially: whole original233.990–244.000ms, sorted234.131–242.341ms. Independently measured stage medians need not sum to whole medians. The 1.015× whole median does not justify production integration; down locality is effectively unchanged and combine gets slower. No serving TPS gain is established.

Sorted GU has253VGPR/55,296B LDS/private0. Both original and sorted BIG down retain168VGPR/36,864B LDS/40B private storage. ISA contains scratch accesses despite zero VGPR-spill metadata; private arrays and compiler spills are distinct. This is an existing baseline issue, not introduced by row sorting.

The isolated store test extracts the exact production helper and uses identical actual427 BIG/134 SMALL descriptors and fragment/store order. Synthetic finite nonzero accumulators are checked against CPU expected values for all251,658,240 words in each arm. Same device buffers, only destination map contents change. Warm median scatter5.624ms versus ordered5.220ms. This has only8KiB stage LDS and27/23 compiler VGPRs, unlike the full matrix kernel; its duration is NOT an additive epilogue attribution.

GCEA first-dispatch write requests ×32 total1,006,784,128B scatter and1,005,778,496B ordered, versus1,006,632,960 logical output bytes. Boundary/writeback effects explain small deviations; this calibrates approximate useful store volume for this control only. Full Q2 down previously reported3.815GB writes. Row scatter/store-helper behavior alone therefore does not reproduce that excess. The next source/ISA discriminator is whether repeated private-array scratch accesses in full Q2 down account for extra read/write requests. No claim is made yet about their wall-time cost or recoverable speedup.

## Independent scratch source/CFG audit

The original down ISA places all30 static scratch instructions before the epilogue: nine initial stores, nine repeating-prefetch stores, six initial decode loads and six repeating decode loads. Each nine-store group includes three invalid-weight-row zero alternatives. For this D5120 geometry every M128 tile has128 valid weight rows, so those alternatives are inactive. The first of four Q2 row groups stays in registers; the remaining three each store/reload q and dm (two dwords), while scales remain in registers.

Thus each workitem issues six active dword scratch stores and six loads per K64 slice. There are36 slices (initial plus35 prefetched),256 workitems/CTA and22,440 valid CTAs (40 Mtiles times427 BIG+134 SMALL descriptors). This gives4,963,368,960 source-requested scratch bytes in EACH direction. This is not physical DDR traffic: cache residency, coalescing and writebacks prevent direct comparison with GCEA. It supports testing register-only packet storage, not claiming a specific wall-time gain. Query-tail masking does not eliminate the weight-prefetch accesses. Invalid descriptors and other formats are excluded from this count.
