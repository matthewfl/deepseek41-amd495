# Prefill performance wrap-up: expert precision and execution workload

This report is being completed after correcting a scheduling regression. The tables below preserve the observations made before that correction; corrected measurements will be added after real-request validation. No corrected throughput is claimed yet.

The approximately 200 TPS difference between an older 506 TPS result and a recent 308 TPS result was not a controlled measurement of 2-bit versus 4-bit weights. A new mostly compact-expert run also measured only 317 TPS at 64K. Comparing precision requires the same execution workload and the measured fraction of selections using each representation.

## What changed in the scheduler

The older implementation planned the dependency cone for the entire prompt. The resumable implementation instead treated each 8K service boundary as an independently complete inference prefix. That repeated the late-layer dependency tail and feature capture at every boundary. With 4K internal chunks, this increased routed FFN work by 16.1% at 64K and 17.4% at 128K. With 8K internal chunks, the increases were 18.5% and 19.9% relative to the older 4K schedule.

Commits `8bc0c00d` and `8b4ea648`, with checkpoint boundary corrections `b279f0d7` and `4794e141`, separate the request dependency endpoint from the scheduling stop. An internal continuation retains the full request cone and may carry a partial final feature window. It is never published as a reusable prefix. Explicit cache checkpoints and final completion still compute the state needed for their own endpoint. History allocation remains incremental, and scheduling still yields to peers. The same endpoint policy applies to both native and compact experts.

At fixed internal chunk width, CPU tests establish that splitting execution into 8K service intervals now leaves the FFN work count unchanged. This removes redundant work; it does not change expert precision or activation precision. Four focused CPU tests and the production build passed. The tests also sweep checkpoint positions across multiple scheduling quanta. GPU and HTTP validation are pending below. See [the continuation design note](request-prefill-cone.md) for the state and publication contracts.

## Observed single-request prefill before correction

All fresh measurements use an uncached prompt and two output tokens without speculation. The percentages are conservative lower bounds on native FP4 selections after allowing for decode contributions, not percentages of experts resident in RAM.

| Scenario | Context | Prefill TPS | Native FP4 selections | Routed FFN TFLOP/s averaged over prefill |
|---|---:|---:|---:|---:|
| Historical four-corpus suite, one request at a time | 64K | 506.34 | Not recorded | Not directly measured |
| Current compact-dominant | 64K | 317.14 | ≥8.87% | 3.268 |
| Current compact-dominant | 128K | 325.05 | ≥11.49% | 3.349 |
| Earlier native-enriched request | 128K | 307.92 | ≥50.83% | 3.111 |

The TFLOP/s column counts only useful routed expert matrix operations: the journal explicitly excludes zero routing weights (`ds41-prefill-journal.cuh`), and each nonzero expert selection contributes `2 × 3 × 5120 × 2304 = 70,778,880` FLOPs. Up to 480 selections belong to the two output tokens; that contributes less than 0.0002 TFLOP/s uncertainty here. These are not whole-device utilization numbers: attention, dense/shared projections, routing, padding and format conversion are excluded. They must not be compared directly with advertised INT8 TOPS.

The historical suite used different prompts, actual 4K internal bands, two slots and a smaller context ceiling. Current runs allow four slots and a 450K ceiling. Resident-version counts do not recover the historical routed precision distribution. The 64K and 128K new runs are useful observations, but adaptive residency changed between them, so their difference does not isolate context cost.

Cold planning workers consumed 33.63 seconds summed across the 64K run. That is worker time, potentially overlapping execution, and cannot simply be subtracted from elapsed prefill time. The change in dependency work and planning costs explains concrete sources of regression but does not allocate the entire throughput gap.

## Historical concurrent serving scenario

The last validated untraced four-stream run processed four independent, fresh 128K prompts at **569.63 aggregate TPS**: 524,288 tokens in 920.398 seconds, or 142.41 TPS per stream when dividing aggregate throughput by four. A previous run reached 573.33 aggregate TPS. These precede this scheduling correction and lack a matched routed-precision comparison. They are not single-stream results and do not establish current four-stream throughput. The profile and measured stage traffic are preserved in [the four-stream performance report](current-four-stream-profile.md).

## What the expert representations cost

| Representation | Encoded bytes per expert | Relative to compact |
|---|---:|---:|
| Native FP4 with scales | 18,800,640 | 1.889× |
| Compact IQ2 gate/up and Q2 down | 9,953,280 | 1.000× |
| IQ1 fallback | 6,912,000 | 0.694× |

There are 15,360 routed experts. Their native payload alone would require about 288.8 GB, before other weights, KV and workspaces. Accordingly, normal native-enriched serving is adaptive mixed precision; an all-native in-memory model is not a realistic mode on this machine.

A retained matched synthetic fixture measured the following complete FFN times. Rows mean token rows in one operator, not thousands of context tokens.

| Token rows | Native FP4 ms | Compact ms | Native scheduled TFLOP/s | Compact scheduled TFLOP/s |
|---|---:|---:|---:|---:|
| 64 | 4.318 | 3.465 | 6.29 | 7.84 |
| 128 | 5.743 | 4.265 | 9.46 | 12.74 |

This fixture has eight experts and repeated payload aliases, unlike the full model's working set. Six routes execute but one has zero combine weight; scheduled work counts all six. Native and compact kernels retain different intended activation/rounding contracts. The result is evidence of a 25–35% complete-FFN time difference in that fixture, not a storage-only causal estimate or a prediction of whole-server TPS.

## Memory bandwidth: what was actually measured

Encoded payload bytes describe storage. They are not bytes transferred from DDR: token reuse within an expert, tile rereads, cache hits, activations and scratch traffic all matter.

A retained 64-row counter pass measured GPU downstream read requests over the projection kernels:

| Representation | Read-request MB per graph | Projection duration ms in the same pass | Read-request GB/s |
|---|---:|---:|---:|
| Native FP4 | 333.080 | 3.524 | 94.52 |
| Compact | 146.475 | 2.735 | 53.56 |
| Mixed | 212.145 | 3.225 | 65.78 |

These counters describe GL2C/EA requests, not validated physical DDR bandwidth. They exclude gather, conversion and combine. There is no validated physical-DDR measurement for each complete 64K/128K scenario, so assigning a precise DDR utilization percentage to those requests would be misleading. See [the retained FFN evidence catalog](evidence/precision-ffn-catalog/README.md) for sources and counter definitions.

## Remaining limitations and deferred work

A diagnostic late-context trace attributed kernel time to GGML dispatch operations: 45.72% to `DS41_BULK_FFN` (including its helper kernels), 22.52% to `MUL_MAT`, 17.96% to `FLASH_ATTN_EXT`, 4.42% to `DS4_INDEXER_SCORE` and 9.38% elsewhere. Name-based projection-only classification gives a different FFN fraction, 43.60%, because it excludes helpers. It is a short diagnostic window, not an end-to-end attribution of the tables above. Instruction traces found substantial inactive matrix waves in the compact SMALL kernel and load/LDS dependencies. A four-wave prototype remains unqualified and is not included in the deployed results.

The expert dispatch audit found no duplicated projection math: kernels reject descriptors for other representations before computing. Some conversion scans and inactive dispatches remain when a format is absent. Safely skipping them requires a device-resident census updated on every replay; a host readback would introduce synchronization, and a capture-time assumption would be invalid after residency changes. This is deferred rather than replaced with an unsafe shortcut.

Explicit fast-profile aliases also lack the full profile's exact 8K admission receipts. They therefore cannot yet be treated as a storage-only comparison. The primary comparison uses the same full serving profile and reports its actual expert mixture.

## Validation and corrected results

Pending: short real-request and cached-continuation checks, followed by fresh 64K and 128K measurements using the corrected common dependency schedule. No completion notification has been sent.
