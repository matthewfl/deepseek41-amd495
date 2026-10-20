# DeepSeek adaptive runtime: status at user-requested pause

Recorded 2026-10-20, approximately 16:44 US/Eastern. Work is stopped for review. This report distinguishes the earlier fast runtime, the new integrated source, and component tests.

## Main conclusion

**The complete requested runtime is not finished, and its integrated 64K throughput has not been measured.** An earlier configuration passed both speed targets. The new resumable prefill implementation has not preserved an important optimization from that configuration and currently schedules almost twice as many FFN token-rows. The latest component test shows that the preferred-weight adapter itself has approximately the same FFN latency as the canonical fast path.

I let work expand into memory-accounting coverage, cache infrastructure and quantization experiments before establishing integrated performance. Much of it addresses requested functionality, but I should have compared the old and new execution work much earlier and made the integrated speed checkpoint the critical path. There is no evidence supporting a claim that another round of small kernel tuning will resolve this algorithmic difference.

## Why the new prefill path can be slower

The old monolithic path handles a long prompt largely as one operation. The new stager processes bounded chunks one layer at a time, yields to active decoders, retains expert-version leases, and commits usage records only after a chunk succeeds. Those changes support concurrent serving, cancellation and adaptive experts.

During that restructuring, the stager retained the simpler behavior of processing every row at every layer. The old path already exploited the model's shared KV topology and sliding attention window to avoid work that cannot affect the requested final output:

| FFN work for the recorded 65,553-token prompt | Earlier fast path | Current stager plus final paged token |
| --- | ---: | ---: |
| Layers 0–19 | 65,553 rows at each layer | 65,553 at each layer |
| Layer 20 | 8,209 FFN rows; seven earlier bands perform KV work without FFN | 65,553 FFN rows |
| Layers 21–39 | Shrinking suffixes: 2,577, 2,449, …, 273 rows | 65,553 at every layer |
| Total FFN token-rows | **1,346,344** | **2,622,120** |
| Equivalent full-prompt FFN layers | **20.538** | **40** |

That is **1.9476 times as much FFN work**, before accounting for differences in attention and other operations. It is a work-count comparison, **not a measured 1.9476× wall-time slowdown**. The new full-model speed remains unknown.

The old behavior is directly visible in [the preserved server log](../records/decode-first-combined-server.log): layer20's seven `kv-only` bands and the later `causal-tail` rows. Its timing breakdown reports approximately 59.94 seconds in FFN and 52.51 seconds in attention compute during a 127.64-second model prefill.

Restoring this requires more than switching a kernel flag. The stager must reuse the existing conservative suffix plan, preserve full required KV work at layer20, select the correct residual/HC row views, and validate usage journals against the rows actually executed at each layer. Skipped FFN rows must not be counted as executed. This port was only beginning when work was stopped. The proposed tighter DeepInfer/YoCo compaction is separate and is not needed to restore the old behavior.

## What has actually been measured

| Measurement | Result | Scope and limit |
| --- | --- | --- |
| Earlier combined configuration, uncached 64K+ request | **513.51 prefill TPS; 11.77 strict decode TPS** | Passed the existing speed audit, including 511 decode steps and the ten-minute cap. This is the older configuration, not the complete adaptive runtime. [Audit](../records/decode-first-combined-audit.json) |
| Latest adaptive sampling campaign | 32 requests: median **12.85 decode TPS**, minimum **9.79** | Only512-token context; CPU builds overlapped calibration. Diagnostic, not quiet 64K qualification. |
| Eight fresh continuation prompts | Median **12.91 decode TPS** | Same short-context limitation. [Execution and summaries](../records/native-stratified-8fd65e1-execution.json) |
| Full-geometry FFN component, 8,192 rows /384 experts /6 routes | Canonical **286.799 ms**; preferred **287.551 ms**; preferred with capture **287.060 ms** | Random valid quantized weights; matching nonzero output hashes. No significant adapter regression demonstrated by this case. It is not full-model throughput. |

The latest FFN component log is `/home/llm-server/ds41-lucebox-prefill-ffn-check/adaptive/prefill/ffn-capture-uniform-gpu.log`. Its planned trace-only follow-up was stopped. No further kernel tuning was authorized after the pause request.

## Implementation and verification status

| Requirement / subsystem | Current evidence | Still missing |
| --- | --- | --- |
| Resident compact experts with asynchronous higher-precision upgrades | Live short-context runs maintained baseline coverage and published native higher-precision hot versions without worker errors | Integrated64K/concurrent/pressure qualification |
| Sampling and idle expert requantization | Real activation capture, bounded training/heldout retention, idle evaluation and frozen older cohorts run | **No learned requantized expert update has passed all publication gates in the latest live campaign** |
| Independent validation data | First strict export: layer3/expert13,20 distinct rows,9 training request identities and2 heldout identities | Only3 heldout identities appeared over40 requests; after freezing an older pair there was no separate fresh pair for publication |
| Generated-sequence comparison | Fifteen recorded teacher positions compared with the official released checkpoint encoding:11 top-token matches; mismatched official tokens ranked196,19,58 and8 | Broader generated-sequence evaluation and accepted-update regression/rollback demonstration. This is **not** comparison against an all-BF16 reconstruction of the full model |
| Resumable staged prefill | Actual GPU tests pass for two layers, six experts,64 rows, compression ratios1 and2; cancellation/restart, exact cache state, journal integrity, D2D import and continuation logits | Actual full model,8192-row scheduling, Engram I/O integration and64K performance |
| First staged HC boundary | Fixed an unintended640MiB CPU HC buffer at8192 rows using the existing GPU repeat kernel; coherent build and small GPU oracle pass | Full-model timing effect |
| Pinned numerical buffers and bounded workspace | Pinned HC/activation transport, native KV buffers, reusable Engram I/O scratch, cache/graph metadata and gathered upload arenas implemented; CPU ownership/free tests pass | Full-run memory observations under pressure/recovery. Source coverage qualification is not a universal runtime-memory proof |
| Gathered output transport | Actual GPU bounds/canary test passes; matching continuation logits and zero inactive rows | Actual1/2/4-stream HTTP numerical/fairness checks |
| Continued-request KV reuse | Existing serial generated-turn reuse was tested earlier. New paged in-place completed-turn reuse has CPU bookkeeping/syntax tests | New paged feature is **unmerged, opt-in and not HTTP/GPU qualified** |
| MTP speculation | Native artifact and earlier integration work exist;8GiB remains reserved in admission | Not enabled or qualified in the current strict adaptive bulk profile; complete integrated MTP remains unfinished |
| HTTP serving | Existing server/API infrastructure is reused | Complete adaptive profile has not yet passed end-to-end HTTP qualification |

The initial bulk profile is deliberately limited to the audited native text-only, no-MTP, GPU-argmax-compatible request path. Stochastic sampling and penalties need a qualified reusable sampler workspace before claiming equivalent pinned numerical coverage. This limitation is not completion of the eventual general serving design.

## Quantization experiment: useful result, separate from runtime completion

The upstream EXL3 ROCm quantizer was tested on actual exported expert3/13 inputs. Its saved artifacts used **8,893,464 bytes versus9,953,280 bytes**, and heldout weighted-FFN NMSE was **0.046365 versus0.114217** for the current decode path: **10.65% less storage and59.4% lower local error**. Both heldout requests improved. Reloading saved trellis/scales reproduced evaluated weights bitwise.

This covers four heldout rows from two requests. It is a scalar local expert comparison, not improved full-model answer quality, native inference speed, or an accepted online update. EXL3 is **not integrated into the server**. Its further integration is deferred. [Detailed result and limitations](EXL3_ACTUAL_EXPERT_EQUAL_STORAGE_RESULT.md), [source-only kernel feasibility review](EXL3_ROCM_NATIVE_KERNEL_FEASIBILITY.md).

## Exact code and evidence checkpoint

- Main runtime: `/home/llm-server/ds41-lucebox-serving`, branch `ds41-adaptive-serving`, HEAD **`4cacc9e`**. The latest coherent server build completed successfully; there has been **no full-model run of this HEAD**.
- GPU executor proof uses preserved source **`62d5d6e`** and immutable archive/libraries in `adaptive/build-stager-device-init-62d5d6e`. Proofs are committed as `d85853a` and `df13360`; see `adaptive/prefill/stager-executor62-manifest.json` and `stager-pinned-transport62-manifest.json`.
- The newest gathered upload arena and bounded-profile activation are `ca7a8b2` and `4cacc9e`. These build and have source/CPU review; they were not included in the earlier GPU proof bundle.
- Unmerged paged KV reuse: `/home/llm-server/ds41-lucebox-paged-reuse`, commits **`d2eff9f` / `8d9677f`**. Kept out of the first performance checkpoint.
- Causal-cone work is unfinished in `/home/llm-server/ds41-lucebox-causal-cone`: modified private prefill header and untracked planner/manifest headers. These are preserved WIP, not a working port.
- Control/report repository: `/home/llm-server/ds41-adaptive-runtime`, branch `decode-first`. Execution records bind tested binaries, source hashes, parameters and process identities. Quantization artifacts are private under `cache/quality/exl3-actual-l3e13-equal-storage`, with committed hashes rather than model blobs in Git.

## Work remaining if explicitly resumed

The immediate performance checkpoint should exclude further EXL3 integration, general allocator cleanup and new cache features. It should restore the old conservative prefill work reduction, check small state/journal parity, then measure an uncached64K+ request with at least128 output tokens under the ten-minute cap. If the current unpruned integrated path is measured first, label it as the new baseline and retain the work-count explanation; do not confuse it with the earlier500TPS configuration.

After performance is established, the complete goal still requires a learned expert update passing local and sequence gates, actual continued-HTTP KV reuse,1/2/4-stream behavior, pressure/recovery, and MTP integration. Those requirements have not been removed from the goal.

## Stopped state

All three agents were interrupted/stopped. The full-model server from the calibration run had already exited normally. The latest root build session is terminal with exit0. A user-process check found no model server, benchmark, profiler or compiler jobs remaining, and the shared GPU lock was free. WIP and unmerged branches are preserved. No further implementation, tests, benchmarks or background work will run until requested.
