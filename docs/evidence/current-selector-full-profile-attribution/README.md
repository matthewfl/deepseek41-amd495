# Current selector full-profile attribution

Finalized execution8071 returned0 using the qualified main parser (SHA655e24f3…). One CPU thread/nice19; no build/GPU. Exact prompt/runtime/terminal gates are in [the completed-run closure](../current-selector-full-profile-completed/README.md). Raw artifacts and full per-band/layer/member reports remain under `/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-hip-profile-v4`.

**Instrumented HTTP window1070.785126s; not new untraced TPS or a regression/gain comparison.** Four actual131072-token requests,524288fresh/0cached,accepted=true. Clock offset2ns, boundary uncertainty47ns. All663569 dispatches have unique native-PID HIP correlations; no unmatched/ambiguous/cross-boundary API assignment. Kernel sums1016.447842s versus unique interval union1016.447799s. Uncovered wall54.337327s is5.075% of HTTP, NOT automatically CPU execution/removable cost; SDMA is not in kernel trace. Recorded family overlap0.801microseconds, summed-kernel overlap43.212microseconds. All HTTP host, phase GPU and band GPU partition closure deltas are0; no equal-rank cohort-leaf ambiguities.

## Temporal stages

These are disjoint **host wall** buckets and temporal GPU interval unions. Parent/child buckets are not added twice. Correlation-owned stage durations agree here because no recorded kernel crossed its phase boundary. Most-specific `ds4.layer_range` owns545.105s inside member preparation; it is a child label, not another545s budget.

| Stage | Exclusive host seconds | Kernel interval union seconds |
|---|---:|---:|
| prepare_member | 579.835 | 545.521 |
| packed_compute | 455.177 | 454.006 |
| finish_member | 24.040 | 16.671 |
| unassigned | 5.790 | 0.245 |
| layer | 4.479 | 0.004 |
| packed_allocate | 1.271 | 0.000 |
| packed_retire | 0.125 | 0.000 |
| packed_build | 0.035 | 0.000 |
| band_gap | 0.033 | 0.000 |

There are64 observed bands,2560layer markers,10240prepare markers, but only1305packed-compute invocations/5220finish markers. A layer marker does not prove full FFN work or unpruned rows. No40-layer×row useful-FLOP estimate is inferred.

## Kernel families

Seconds are summed dispatch durations. Percent denominator is the entire1070.785126s HTTP window, not a device-busy ratio. Family union/sum values and launch-stage cross-table are in JSON; unions from different families can overlap and are not added to infer utilization.

| Family | Calls | Seconds | HTTP fraction |
|---|---:|---:|---:|
| dense_GEMM | 87,647 | 273.941 | 25.58% |
| compact_GU | 2,610 | 151.214 | 14.12% |
| compact_down | 2,610 | 97.082 | 9.07% |
| attention_fused | 4,540 | 81.004 | 7.56% |
| native_GU | 2,610 | 69.391 | 6.48% |
| conversion | 236,138 | 65.991 | 6.16% |
| indexer | 2,800 | 43.227 | 4.04% |
| native_down | 2,610 | 41.826 | 3.91% |
| HC | 42,744 | 40.475 | 3.78% |
| copy_fill | 146,386 | 29.366 | 2.74% |
| normalization | 35,413 | 27.865 | 2.60% |
| selection | 6,814 | 15.953 | 1.49% |
| routed_FFN_combine | 1,305 | 15.601 | 1.46% |
| attention_Qpack | 4,540 | 14.901 | 1.39% |
| attention_other | 756 | 13.544 | 1.26% |
| routed_FFN_prep | 3,915 | 10.626 | 0.99% |
| attention_inverseRoPE | 4,540 | 9.436 | 0.88% |
| native_FFN_prep | 1,305 | 6.358 | 0.59% |
| UNKNOWN | 55,350 | 5.121 | 0.48% |
| rope | 18,936 | 3.524 | 0.33% |

Within preparation: dense232.103s, conversions56.740s,indexer43.221s,HC31.794s,norm25.281s,copy16.434s,recognized topk15.946s; attention fused81.004s plus Qpack14.901s,inverseRoPE9.436s,other13.530s. These are disjoint family labels, not a source-complete HC/dense projection census. In particular true-F32 HC GEMMs remain inside dense_GEMM and HC normalization inside normalization; HC40.475s is not complete HC pipeline time.

Within packed compute: compactGU151.214s/down97.082s,nativeGU69.391s/down41.826s,shared/otherdense41.838s,combine15.601s,FFNprep10.626s,nativeprep6.358s,conversions9.243s,copy4.853s,norm2.580s andUNKNOWN3.393s. Do not infer active routes or payload bytes from launch capacity or wrong-format/sentinel CTAs. Finish is HC8.679s plus copies7.993s in kernel intervals.

UNKNOWN is55350calls/5.120918s,0.478% of HTTP (0.504% of kernel sum). Largest unidentified labels are argsort1.607s,standaloneSwiGLU1.531s,row-reduce0.813s andsoftmax0.617s. These names are retained explicitly rather than silently folded into selection/FFN/HC. UNKNOWN is too small to hide the major budget, but classification is not perfect.

## Scope and next decision

Prepare579.835s and packed455.177s dominate the actual host phase budget; GPU intervals cover545.521s and454.006s respectively. This does not support treating launch/build/allocation gaps as the missing factor. Compact/native GU together220.606s and down138.908s are distinct measured populations. Eliminating any one component is not a1000TPS forecast. No fresh arithmetic count, DDR bytes or physical roof is supplied.

The next focused OFFLINE attribution is the232.103s preparation dense family by actual grid/precision/source packet (especially true-F32 HC mix vs ordinary BF16 projections), using existing dense-role census rules and exact dispatch evidence before another kernel variant. The qualified HC fusion remains pending separate actual-model quality acceptance; this trace did not enable it. Old GU/down tiling, XOR, vendor and ring negatives are not reopened. No new GPU experiment is proposed by this report.

Actual policy/clock scope differs from the untraced baseline:35severe memory-policy samples occur near7–41s (swap0), finalhot290versus18, median sparse GPU frequency1.537GHzversus1.949GHz under different instrumentation/runtime conditions. No causal pressure/clock correction, SDK-overhead subtraction or scaling of old stage budgets is performed. See completed closure for full context and exact pin/pressure timelines.

Reproduce with the documented terminal-only command in [parser qualification](../current-profile-attribution-parser/README.md). `attribution.json` preserves actual input hashes, whole-window/family/stage/UNKNOWN closure, parent/child scope labels and full-report hashes. No current-profile trace was parsed before all monitor gates completed.
