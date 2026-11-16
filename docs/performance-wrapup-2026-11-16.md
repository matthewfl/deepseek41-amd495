# Prefill performance wrap-up: expert precision and execution workload

The corrected runtime measured **422 TPS at 64K** and **460 TPS at 128K** after a bounded warm-up, with conservative native FP4 selection shares of **30.6%** and **33.2%**. The 128K lower-native run measured 423 TPS; the earlier pre-correction lower-native run measured 325 TPS. Activation precision and power mode were not changed. These are single-request prefill results, not four-stream aggregate rates.

The scheduling regression is fixed and tested. The report preserves both the earlier measurements and the corrected observations, including a slower cold run whose admission costs must not be hidden.

The approximately 200 TPS difference between an older 506 TPS result and a recent 308 TPS result was not a controlled measurement of 2-bit versus 4-bit weights. A new mostly compact-expert run also measured only 317 TPS at 64K. Comparing precision requires the same execution workload and the measured fraction of selections using each representation.

## What changed in the scheduler

The older implementation planned the dependency cone for the entire prompt. The resumable implementation instead treated each 8K service boundary as an independently complete inference prefix. That repeated the late-layer dependency tail and feature capture at every boundary. With 4K internal chunks, this increased routed FFN work by 16.1% at 64K and 17.4% at 128K. With 8K internal chunks, the increases were 18.5% and 19.9% relative to the older 4K schedule.

Commits `8bc0c00d` and `8b4ea648`, with checkpoint boundary corrections `b279f0d7` and `4794e141`, separate the request dependency endpoint from the scheduling stop. An internal continuation retains the full request cone and may carry a partial final feature window. It is never published as a reusable prefix. Explicit cache checkpoints and final completion still compute the state needed for their own endpoint. History allocation remains incremental, and scheduling still yields to peers. The same endpoint policy applies to both native and compact experts.

At fixed internal chunk width, CPU tests establish that splitting execution into 8K service intervals now leaves the FFN work count unchanged. This removes redundant work; it does not change expert precision or activation precision. Four focused CPU tests and the production build passed. The tests also sweep checkpoint positions across multiple scheduling quanta. GPU and HTTP validation are reported below. See [the continuation design note](request-prefill-cone.md) for the state and publication contracts.

## Observed single-request prefill before correction

All fresh measurements use an uncached prompt and two output tokens without speculation. The percentages are conservative lower bounds on native FP4 selections after allowing for decode contributions, not percentages of experts resident in RAM. The exact non-native remainder combines compact IQ2/Q2 and any IQ1 fallback; current counters do not provide a trustworthy per-selection split between them. A last-observed format cannot reconstruct that history. Thus these are adaptive-mixture measurements, not all-2-bit versus all-4-bit runs.

| Scenario | Context | Prefill TPS | Native FP4 selections | Routed FFN TFLOP/s averaged over prefill |
|---|---:|---:|---:|---:|
| Historical four-corpus suite, one request at a time | 64K | 506.34 | Not recorded | Not directly measured |
| Current compact-dominant | 64K | 317.14 | ≥8.87% | 3.268 |
| Current compact-dominant | 128K | 325.05 | ≥11.49% | 3.349 |
| Earlier native-enriched request | 128K | 307.92 | ≥50.83% | 3.111 |

The TFLOP/s column counts only useful routed expert matrix operations: the journal explicitly excludes zero routing weights (`ds41-prefill-journal.cuh`), and each nonzero expert selection contributes `2 × 3 × 5120 × 2304 = 70,778,880` FLOPs. Up to 480 selections belong to the two output tokens; that contributes less than 0.0002 TFLOP/s uncertainty here. These are not whole-device utilization numbers: attention, dense/shared projections, routing, padding and format conversion are excluded. They must not be compared directly with advertised INT8 TOPS.

At the same nominal 128K context, the earlier native-enriched observation was 307.92 TPS versus 325.05 TPS for the later lower-native run: a difference of about 17 TPS, not 200. These remain unmatched runtime/residency observations, so even that smaller difference is not a precision-only estimate.

The historical suite used different prompts, actual 4K internal bands, two slots and a smaller context ceiling. Current runs allow four slots and a 450K ceiling. Resident-version counts do not recover the historical routed precision distribution. The 64K and 128K new runs are useful observations, but adaptive residency changed between them, so their difference does not isolate context cost.

Cold planning workers consumed 33.63 seconds summed across the 64K run. That is worker time, potentially overlapping execution, and cannot simply be subtracted from elapsed prefill time. The change in dependency work and planning costs explains concrete sources of regression but does not allocate the entire throughput gap.

## Historical concurrent serving scenario

The last validated untraced four-stream run processed four independent, fresh 128K prompts at **569.63 aggregate TPS**: 524,288 tokens in 920.398 seconds, or 142.41 TPS per stream when dividing aggregate throughput by four. A previous run reached 573.33 aggregate TPS. These precede this scheduling correction and lack a matched routed-precision comparison. They are not single-stream results and do not establish current four-stream throughput. The packed cohort path already used full-request endpoints; the serial resumable correction therefore must not be extrapolated into a four-stream speedup. The profile and measured stage traffic are preserved in [the four-stream performance report](current-four-stream-profile.md).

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

A separate production-module fixture with a retained four-member route histogram measured the following BIG kernels. Each row uses the duration and request counters from its own dispatch. These are different workloads across representations, not a matched precision pair or a summed critical path.

| Expert projection | Duration ms | Logical useful TFLOPs | Read requests GB | Write requests GB | Read-request GB/s | Useful TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| Compact gate/up | 93.827 | 1.6830 | 6.1327 | 0.1872 | 65.36 | 17.94 |
| Compact down | 57.899 | 0.8415 | 5.6040 | 0.7299 | 96.79 | 14.53 |
| Native gate/up | 33.186 | 0.4601 | 4.4522 | 0.0470 | 134.16 | 13.86 |
| Native down | 16.758 | 0.2301 | 0.6399 | 0.1992 | 38.19 | 13.73 |

The request bytes remain distinct from physical DDR traffic. These kernel rates also differ from the request-average FFN rates because the latter divide FFN work by the entire prefill duration, including other model work and admission. Sources and fixture limits are in [the four-stream profile](current-four-stream-profile.md).

## Remaining limitations and deferred work

A diagnostic late-context trace attributed kernel time to GGML dispatch operations: 45.72% to `DS41_BULK_FFN` (including its helper kernels), 22.52% to `MUL_MAT`, 17.96% to `FLASH_ATTN_EXT`, 4.42% to `DS4_INDEXER_SCORE` and 9.38% elsewhere. Name-based projection-only classification gives a different FFN fraction, 43.60%, because it excludes helpers. It is a short diagnostic window, not an end-to-end attribution of the tables above. Instruction traces found substantial inactive matrix waves in the compact SMALL kernel and load/LDS dependencies. A four-wave prototype remains unqualified and is not included in the deployed results.

The expert dispatch audit found no duplicated projection math: kernels reject descriptors for other representations before computing. Some conversion scans and inactive dispatches remain when a format is absent. Safely skipping them requires a device-resident census updated on every replay; a host readback would introduce synchronization, and a capture-time assumption would be invalid after residency changes. This is deferred rather than replaced with an unsafe shortcut.

Explicit fast-profile aliases also lack the full profile's exact 8K admission receipts. They therefore cannot yet be treated as a storage-only comparison. The primary comparison uses the same full serving profile and reports its actual expert mixture.

## Validation and corrected results

Raw qualification artifacts retain the earlier `>500 TPS` and `>50% native` gates; their `passed: false` does not mean the HTTP request or correctness checks failed. The current goal is this comparison and wrap-up.

The production build and four focused CPU tests passed, including the checkpoint-position sweep. A fresh 16K HTTP request completed at 378.70 TPS. Its follow-up reused 16,385 cached tokens and processed nine new tokens; a repeat reused 16,393 and processed one. The first continuation harness invocation incorrectly retained its default 64K size target; the stream itself succeeded, and rerunning with the correct 16K target passed.

| Corrected scheduler scenario | Context | Prefill seconds | TPS | Native FP4 selections | Logical routed FFN TFLOP/s |
|---|---:|---:|---:|---:|---:|
| Fresh short smoke | 16K | 43.264 | 378.70 | ≥1.58% | 3.559 |
| Fresh request with cold memory funding | 64K | 234.378 | 279.62 | ≥12.75% | 2.439 |
| Following fresh request | 128K | 309.616 | 423.34 | ≥15.14% | 3.644 |
| Native-enriched after bounded warm-up | 64K | 155.303 | 421.99 | ≥30.63% | 3.680 |
| Following native-enriched request | 128K | 285.009 | 459.89 | ≥33.21% | 3.958 |

The first corrected 128K run (423.34 TPS) is 30.2% faster than the pre-correction 325.05 TPS observation, while its native FP4 share rose. Routed nonzero selections fell from 19,081,826 to 15,938,358, a 16.5% reduction. This supports removing redundant work; it is not a controlled allocation of the entire gain to one cause, because residency and workspace state also changed.

At 64K, selections fell from 9,540,657 to 8,076,738, a 15.3% reduction, but end-to-end TPS worsened. Journal inspection found roughly a minute of admission funding before compute, including 50 distinct cold IQ1 preparations with 64.34 seconds summed preparation time. This is real memory preparation, not slower expert matmul. Worker-time sums are not automatically additive elapsed delays, so the table retains the measured 234.378 seconds rather than publishing a hypothetical corrected TPS.

Admission also requested one fewer spare page than the immediately following execution step. At this boundary that caused growth from 257 to 514 blocks and then to 1,028. Patch `9f296109` unifies the conservative two-spares-per-writer policy and avoids the redundant intermediate migration. It preserves the existing reservation and COW safety allowance; it does not eliminate the legitimate IQ1 funding cost. The actual concurrent-pool fixture covers four restored partial-prefix writers and page-boundary append. This allocation patch is separate from the binary used for the measurements above; no measured speedup is assigned to it.

| Corrected request | Minimum host available GB | Peak system GPU GTT allocation GB | Maximum process swap GB | Process storage reads GB |
|---|---:|---:|---:|---:|
| 16K smoke | 16.59 | 167.30 | 0 | 3.43 |
| 64K with funding | 15.94 | 166.82 | 0 | 4.53 |
| 128K following request | 13.03 | 168.66 | 0 | 7.05 |
| 64K native-enriched | 16.02 | 157.74 | 0 | 3.48 |
| 128K native-enriched | 13.06 | 159.74 | 0 | 4.45 |

Memory and storage observations cover the entire benchmark-tool interval, including fitting, prefill, decode and concurrent background work. GTT is a system allocation observation, not per-process unique physical memory; storage reads are process I/O, not GPU DDR traffic. No swap was observed. Power mode remained unchanged. Mean observed GPU power was 50.5 W and 52.5 W for the 64K and 128K intervals respectively; interval-average clocks include admission idle time.

The final warmed pair completed successfully. The 128K run reached 459.89 TPS with a higher native share than the preceding 423.34 TPS observation. This does not mean native FP4 is faster: metadata, memory funding and residency were warmer, and the non-native remainder is not separated into IQ1 and IQ2. Likewise, the higher 128K rate does not establish that longer context is cheaper. Matching those state variables is necessary for a causal precision or context comparison.

The native set grew during the bounded ten-minute enrichment period; the resulting 31–33% selection shares did not reach the earlier 50% target. Native payload cannot all reside in memory. The retained workspace allowance was about 12.94 GB beyond its physical backing at one observation, limiting promotion headroom; cold preparation continued to retire payload and make room. This is a real capacity promise, not a duplicate forecast charge. The reported tests therefore describe the adaptive server actually running, not hypothetical all-FP4 serving.

The corrected binary's SHA-256 and source receipt, compact benchmark results, operation accounting and hardware summaries are archived in [the evidence directory](evidence/performance-wrapup-2026-11-16/README.md). The separately CPU-tested spare-page admission patch is not in that measured binary. No new kernel prototype is part of these results.

## Where to resume later

1. Keep request computation endpoints separate from scheduling boundaries and public checkpoints. The new invariance, partial-feature and checkpoint-boundary tests protect that contract.
2. Measure a controlled precision comparison with a fixed prompt and residency policy, actual chunk traces and exact IQ1/IQ2/native selection counters. Keep admission/funding and steady execution timings separate. Qualify the spare-page admission patch on a cold service restart before assigning it performance credit.
3. Profile the remaining compact SMALL projection inefficiency and evaluate the preserved four-wave prototype with correctness and replay checks. Charge conversion, gather and combine to any proposed replacement. Validate physical DDR counters before claiming bandwidth saturation.
4. Rerun the four-stream workload independently when performance work resumes. The existing 569.63 aggregate TPS result remains the established concurrent baseline; this investigation does not demonstrate the 1,000 TPS goal.

No further performance implementation or benchmark is scheduled as part of this wrap-up.
