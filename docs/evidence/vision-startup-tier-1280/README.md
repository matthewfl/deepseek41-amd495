# Two-slot image execution fallback at 1280 rows

Two-slot models with bound image router biases select startup execution tiers
4096, 3072 and 1280. Text-only two-slot and all four-stream/cohort tier selections
remain unchanged. Context capacity, precision, model payload and image token
budget are unchanged. Larger tiers retain priority when they fit the full
baseline. The startup producer permits 1280 only for the two-slot image profile;
the image envelope evaluates actual 1279/1280 graph dimensions and chronological
threshold cases, rather than borrowing a 1024/2048 allocation estimate. The
existing stager accepts this admitted ceiling.

One official metadata proof used the prepared target and draft from
`~/.cache/ds41-runs/v41-vision-http-v1/server.toml`, the existing catalog, two slots,
context 73728 and image descriptors. It executed the complete startup MTP
producer at both row ceilings. No model tensors were loaded, backend/stream
objects created or numerical GPU graphs executed. The retained allocator recipe
does query ROCm device capabilities while obtaining the HIP buffer type; the log
records this explicitly. CPU work used one thread, nice 19, and a 180-second cap.

| Producer result (bytes) | 2048 rows | 1280 rows |
| --- | ---: | ---: |
| Complete execution floor | 14,568,964,096 | 12,107,321,344 |
| Additive vision allowance | 3,221,225,472 | 3,221,225,472 |
| Kernel pool | 467,173,376 | 415,973,376 |
| Prefill native | 6,098,604,032 | 3,995,357,184 |
| Prefill host | 755,560,448 | 473,530,368 |
| Prefill metadata | 196,579,328 | 171,413,504 |
| Verifier | 1,821,249,536 | 1,821,249,536 |

Both proofs completed. The saving is 2,461,642,752 bytes (2.293 GiB). This is an
allocation-plan reduction, not measured throughput or a fresh physical full-
baseline-fit claim. Runtime physical readmission still checks the actual sample.
Original private build session 43126 and proof session 45736 completed normally;
proof elapsed 67.82 seconds and artifact stat pins were unchanged. Full commands,
environment, binary pins and log remain in
`~/.cache/ds41-runs/vision-tier-1280-v1/`. The included source reproduces the
actual producer call against current source definitions and existing libraries.

The focused CPU policy test confirms only the image two-slot fallback changes,
and exercises a maximum-size image plus short tails under the 1280 ceiling.
The parent separately hardens atomic chunk cuts at the capacity boundary.
