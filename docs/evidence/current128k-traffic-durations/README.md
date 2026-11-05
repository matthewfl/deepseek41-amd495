# Estimated traffic with matching active durations

All volumes use decimal GB/TB. The source models estimate logical operand payloads before cache reuse; they are not measured DDR traffic. Timings come from the completed four-fresh128K profile. The representative dense/attention models and missing route histograms retain their original qualifications.

| Component | MB per prompt token | Estimated GB | Active seconds | Estimated GB/s while active |
|---|---:|---:|---:|---:|
| Routed FFN including prep/combine | 76.0 | 39,837.0 | 495.9 | 80.3 |
| Dense GEMMs | 119.2 | 62,502.9 | 270.1 | 231.4 |
| Attention | 65.8 | 34,491.9 | 148.3 | 232.6 |
| Indexer scoring | 8.3–15.3 | 4,363.3–8,037.6 | 49.6 | 88.0–162.2 |
| **Modeled subtotal** | **269.3–276.3** | **141,195–144,869** | **963.8** | **146.5–150.3** |

The remaining GPU intervals take191.406s and the time outside GPU kernel intervals195.216s, closing to1350.421s. Their traffic is unestimated, not zero. The tiny42.8microsecond overlap across name families is below table precision; exact whole-run GPU union is1155.205112s.

Sum bytes and durations, then divide. Do not add the individual active bandwidths. The previous104.6–107.3GB/s figure divided the same subtotal by the entire1350.421s, including other work and gaps; it was a whole-run average of the modeled traffic, not per-stage bandwidth.

Dense and attention source-request proxies are near the245.314GB/s streaming reference while active. This makes operand reuse and delivery worth investigating, but does not establish DRAM saturation: caches can absorb a significant part of those logical loads.
