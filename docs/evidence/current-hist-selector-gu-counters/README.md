# Current selector GU: known work and same-dispatch counters

Original execution **3971 exited 0**; all six numerical/profiler GDB children exited normally, shared GPU lock released. No device-code build, optimization variant or model load. Host compile 43923 exited 0; review corrected an unused old-kernel regex, native-count diagnostic and runtime precedence before any GPU execution; corrected compile 5343 exited 0. Exact d42af260… HIP bank and c382e331… MMB module are pinned. Native HIP/HSA actual mapped paths and bytes match the full current profile. Both full split/packed outputs, capture/replay, CPU reconstructed q and all referenced-weight checksums pass before/after collection.

The source histogram is `four128k-reuse-diagnostic-v1/route-histograms/band126976-layer0.json`, SHA256 `0f8ad5f3a2fd986d41689bbb2e802eb7409ad295763f7b1ff6028cbbbf646b84`: four 2048-row members. Only historical global expert q and formats are retained. Six distinct experts/token are reconstructed deterministically, independently checked against exact q; actual per-token membership, activations and adaptive payload versions are not retained. Inputs/compact weights are finite synthetic; eight authentic native payloads are mapped onto historical native-format IDs. This is a mechanism diagnostic, not live-model accuracy or current-run route census.

The balanced control retains the same format table and **49,152 total routes / 39,401 compact / 9,751 native**, spreading each format's routes over its leased experts. It does not equalize BIG-only work:

| Compact class | Historical q arm | Balanced control |
|---|---:|---:|
| BIG experts / descriptors | 171 / 352 | 376 / 376 |
| BIG useful / issued16 rows | 35,668 / 36,912 | 39,401 / 42,112 |
| BIG issued WMMA calls | 212,613,120 | 242,565,120 |
| SMALL useful / issued16 rows | 3,733 / 4,768 | 0 / 0 |

Useful GU FLOPs are `4*5120*2304*q`; issued work replaces q with `16*ceil(q/16)`, and WMMA count divides issued FLOPs by 8192. Capacity grid 18×769 is not active-CTA count. BIG matrix padding is 3.49% historical versus 6.88% balanced, not an unexplained multi-fold work inflation.

## Exact collection and result

Two separate groups per arm: GCEA read/write, then SQ work events. Each CSV's sole counter dispatch joins the exact current `mmb_iq2_selector_routed_glu_kernel<128,128,32,64,48,true>` kernel and is wholly inside the same-process `prefill_ffn scenario=0 mode=packed8192` ROCTX interval; block256, capacity grid18×769, LDS55,296/private0. The ordinal was verified by these joins, not assumed from the requested fifth match. Each JSON contains exactly one counter callback: two GCEA derived values, or 80 SQ raw records =20 instances×four metrics. JSON sums match CSV. No combined group, replay or silent cross-pass duration substitution.

| GCEA same-dispatch result | Historical q | Balanced |
|---|---:|---:|
| Duration ms | 93.827200 | 99.955478 |
| Read / write request GB | 6.132715 / 0.187242 | 5.342681 / 0.200491 |
| Read / write request GB/s | 65.362 / 1.996 | 53.451 / 2.006 |
| Useful / issued TF/s | 17.938 / 18.563 | 18.600 / 19.880 |
| Read bytes / issued WMMA | 28.8445 | 22.0258 |

GCEA SIZE_REQ×32 is the retained calibrated request domain, **not independently proven physical DDR**. Read-only streaming bandwidth is not used as a mixed read/write utilization denominator. This is one collection per arm, not an untraced performance benchmark or a stable clock-controlled speed ratio.

| SQ raw event / known issued WMMA | Historical q | Balanced |
|---|---:|---:|
| SQ_INSTS_VALU | 7.26570 | 6.89856 |
| SQ_INSTS_LDS | 1.34856 | 1.29509 |
| SQ_INSTS_FLAT | 0.56086 | 0.52823 |
| SQ_INSTS_TEX_LOAD | 0 | 0 |

SQ-pass durations are separately 89.727082/100.175600 ms. The VALU event includes matrix work and is not old ATT's other-VALU numerator. No subtraction or busy/eligible-wave/utilization estimate is made. Raw-WMMA calibration already proved SQ work cycles are not a matrix-busy denominator. FLAT may include different operation classes; it is not a byte counter.

## Logical source traffic and decision

For historical BIG, representation-level encoded payload per N descriptor totals **2.141061 GB** (2.076181 GB codes +0.064881 GB base scales); repeated BF16 B loads across 18 output-channel tiles are **6.574326 GB**; BF16 hidden output is **0.164358 GB**. Balanced corresponding values are **2.287043 / 7.262392 / 0.181560 GB**. GCEA read divided by encoded-plus-repeated-input payload is 0.704/0.559; this is a cross-domain ratio, not a physical amplification factor. Cache reuse and omitted metadata/codebook references prevent equating the domains.

Literal lane references are larger: each IQ2 8-byte code packet is repeated across four decoder lanes; each cached base half is loaded once/K256 by eight lanes/row. Historical raw-code lane references are 8.304722 GB, scales0.519045 GB. Two uint4 selector/sign references per eight decoded values add **33.218888 GB** of source references, backed by an immutable **6144-byte** table. These are source load references, not extra independent owners or DDR bytes; do not add them to GCEA or representation-level payload. Actual compiler requests/cache sharing are a separate domain.

Historical read requests per issued WMMA rise **30.96%**, while SQ VALU per issued WMMA rises **5.32%**. Padding cannot explain a large arithmetic-rate gap here. The different reconstructed gather membership can change activation locality, so excess requests cannot be assigned wholly to weights or decoder traffic. These results do not establish global delivery saturation or enough removable work for a 20% complete-FFN gain. Remaining families need comparably current, correctly normalized measurements before choosing an architecture.

### Existing BF16 input prepacking coverage

`iq2-wide-gu` and `actual-compact-ffn` already charged explicit expert-contiguous BF16 gather together with BM64/BN256. The latter measured 1.0598× GU and 1.0388× routed path, before current selector integration. It does not isolate same-BM128/BN128 prepack-only behavior. The strong activation row-alias control gave only 1.035× despite a 53% request drop.

A full 49,152×5120 BF16 route plane adds 503,316,480 bytes of writes plus the same nominal source reads (source has only83,886,080 unique bytes before six-route reuse). Compact-only historical payload would be403,466,240 bytes. Packed rows still reload across18 M tiles and expand the shared input address working set roughly sixfold. With the unchanged production kernel, identity source-row metadata would still be loaded and used in address arithmetic: opaque row IDs do not make the compiler remove that work. A compile-time contiguous-input specialization would be a different control. No new prepack/profile or >=20% forecast is justified by this accounting alone.

Reproduce source preparation with `bench/prepare_current_hist_gu_profile.py`; frozen reviewed plan/driver pins are in this receipt. Run only through separately authorized shared-lock driver. Reproduce all numerical normalization and single-callback integrity checks offline with `python3 bench/analyze_current_hist_gu_profile.py`.
