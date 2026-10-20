# DeepSeek adaptive runtime: benchmark, profile and target budgets

## Outcome

The current native-weight configuration completes a real 65,536-token prefill at **175.00 TPS**, followed by **0.5074 strict decode TPS** over 15 actual forwards. This misses the requested **500 prefill / 10 decode TPS** by factors of 2.86 and 19.71. The newer component improvements have not made this a competitive full-model engine.

Profiling identifies different problems in prefill and decode. Prefill spends substantial time executing the entire prefix at all 40 layers, routed expert computation/loading, and indexer selection. Decode spends much more on dense projections and host/IO gaps than on the actual KV attention kernel. Another small attention-kernel gain would not close either gap.

This is a performance diagnosis, **not quality qualification or completion of the adaptive design**. There was no new kernel optimization in this pass. Both processes exited normally; no benchmark remains running. No root change is requested.

## Configuration and measurement limits

Benchmark revision: `6e2563e`. Profiling instrumentation: `3058777`. Model/operator sources are fingerprinted in the result JSON; the benchmark invocation is retained in `records/checkpoint-native-64k-manifest.json`.

- Official checkpoint `DeepSeek-V4.1-Flash-1017`, canonical native expert FP4 and native dense/Engram storage. No external compact FP2S expert base; approximately 269 GiB of main expert bytes cannot all fit in RAM.
- Expert cache 96 GiB; 32 IO workers and prefetch slots; streamed expert groups of eight; 32,768 routed rows/chunk. NVMe Engram with 512 MiB prefetch allowance.
- Bulk prefill GEMMs, packed WMMA expert dispatch/pair FP4 decoding, fused sparse attention and score reuse, 256 MiB bounded fused index scoring with stable ties, compiled indexer QAT, BF16 compressor projection, native HC split/fusion. Dense and attention chunks are 2,048 rows.
- **Suffix prefill disabled; MTP disabled.** This measures the ordinary whole-target schedule, not the full adaptive/MTP serving policy. Experimental arithmetic remains globally unqualified.
- Frozen source-review prompt token prefix; exactly 65,536 inputs; no reused prefix; direct model API rather than HTTP/template acceptance. Sixteen output tokens include the first token supplied by prefill; decode TPS counts only the following 15 actual forwards.
- Thirty-two CPU threads, GDB, exclusive suite lock, manual launch, 600-second inference deadline per pass. Startup preparation is outside prefill; first-use compilation inside inference is included. Dynamo unique graphs increase from four to eleven during the benchmark prefill.
- The first run has module CUDA/HIP event instrumentation but no torch.profiler capture. A separate second run profiles actual prefill layers 2 and 24 and one extra decode at position **65,551**. Profiles include shapes and module annotations. Export/compression and instrumentation affect the second run; do not use it as the main throughput result.

## Actual benchmark results

| Measurement | Result |
| --- | ---: |
| Full uncached prefill | 374.482 s; **175.004 TPS** |
| Fifteen strict decode forwards | 29.562 s; **0.5074 TPS** |
| First decode forward | 7.076 s |
| Remaining fourteen forwards | **0.6226 TPS** |
| Last five forwards | **0.7548 TPS** |
| Prefill expert loads | 15,057 |
| Decode expert loads | 984 total; 155 on first step, 25 on last |
| Whole-request prefill physical reads | 234.02 GiB (`/proc/self/io read_bytes`) |
| Prefill logical bytes read | 269.67 GiB (`rchar`, includes buffered reads) |
| Decode physical reads, first / last step | 2.691 / 0.425 GiB |
| Torch peak allocated | 129.13 GiB |
| GTT usage after prefill | 140.92 GiB |
| Model process swapped after prefill | 1.061 GiB |

System swap use increased by 6.44 GiB between the pre-inference and post-prefill samples. These snapshots demonstrate a memory-pressure concern, not its cause or exact latency contribution. They do not establish that every physical read is an expert read. Similarly, initial prefill is uncached in the model/KV sense, not a guaranteed cold Linux filesystem cache.

The profiled repeat completed at 163.17 prefill TPS and 0.5323 decode TPS before its extra profiled token. Its prefill took 401.641 seconds, including trace capture/export. Differences from the first run mix instrumentation, caching and runtime effects; they are not a controlled speedup/regression measurement.

For comparison, the older completed adaptive compact-FP2S diagnostic was 215.24/0.8456 TPS, and the preserved Lucebox compact baseline was 501–503/11.4–11.6 TPS. **Those use different expert representations.** Their speed does not prove this native streaming configuration should match them without a residency/precision change.

## Prefill: where the elapsed time goes

These are full-benchmark GPU-stream module spans, including intervening host/IO waits. Indexer is nested in attention and is subtracted below to avoid double counting. The residual includes HC, norms, embedding/head, compilation, inter-module work and measurement overhead; it is not all Python overhead.

| Exclusive accounting bucket | Current seconds | Share |
| --- | ---: | ---: |
| Attention excluding nested indexer | 115.14 | 30.7% |
| Indexer | 22.43 | 6.0% |
| FFN | 179.87 | 48.0% |
| Engram modules | 5.54 | 1.5% |
| Remaining elapsed time | 51.51 | 13.8% |
| **Total** | **374.48** | **100%** |

Cache statistics accumulated through decode report 112.0 seconds acquiring experts, 10.1 seconds preparing descriptors and 70.5 seconds dispatching routed work. These are host wall spans with overlapping GPU work, accumulated across phases. They are evidence of substantial loading/control costs, **not additional time to add to this table**.

### Actual prefill kernel samples

Each profile covers a whole actual layer processing 65,536 query rows, rather than extrapolating random data. Layer 2 has 32,768 compressed keys; layer 24 has 65,536. CPU launch correlation maps each kernel to its deepest annotated module; all kernels have matched launches. Module norms outside attention/FFN are in other.

| GPU execution category | Layer 2 ms | Layer 24 ms |
| --- | ---: | ---: |
| Attention excluding indexer | 2,963.95 | 2,853.08 |
| Indexer | 1,581.39 | 3,379.44 |
| FFN | 2,506.87 | 2,574.83 |
| Other | 679.73 | 892.08 |
| **Summed kernel time** | **7,731.94** | **9,699.42** |
| Kernel launches | 40,033 | 36,472 |
| First-to-last kernel span | 9,707.03 | 14,903.94 |
| Time with no kernel running within that span | 1,975.10 | 5,204.52 |

The uncovered intervals include instrumentation, host work, IO and synchronization; this trace alone cannot assign them to one cause. Summed GPU time and wall time are different quantities. Kernel overlap is negligible in these captures; union accounting is included in the machine-readable summaries.

Largest kernel groups:

| Work | Layer 2 ms / launches | Layer 24 ms / launches | Geometry or interpretation |
| --- | --- | --- | --- |
| Routed expert `project<4,128,true>` | 1,707 / 147 | 1,748 / 147 | Packed native expert prefill projection; module input `[1,65536,5120]`; launch metadata retained, individual routed GEMM dimensions not exposed by torch CPU-op records |
| Sparse attention `run_kernel` | 1,121 / 32 | 1,219 / 32 | 2,048-query tiles, 64 heads × 512 dimensions; raw window 128 plus selected compressed keys |
| Index score kernel | 657 / 512 | 1,204 / 529 | Query batches 128 / up to 124; compressed key counts 32,768 / 65,536 |
| Top-k digit counting alone | 474 / 4,096 | 1,392 / 4,232 | Stable-selection integer scores shaped `[1,128,32768]` / `[1,124,65536]`; excludes gather and score-packing kernels |
| Final attention output GEMM | 286 / 32 | 281 / 32 | `[2048,8192] × [8192,5120]` |
| Full-query projection GEMM | 230 / 32 | 219 / 32 | `[2048,1280] × [1280,32768]` |

The indexer does more than matmul: integer score preparation, multi-pass top-k and gathering launch many kernels and process large score tensors. Preserving stable tie behavior matters when evaluating a faster selection implementation. Vendor dense GEMMs are already substantially better than the forced-Triton candidate tested previously; replacing them indiscriminately is not supported by the evidence.

## Decode: KV attention is not the main bottleneck

The extra profiled token is after a real 64K prefill and fifteen decode steps. It took 1.803 seconds instrumented, loaded 47 experts, and launched 8,453 kernels. Kernel execution union was about **270.84 ms** in a **1,585.65 ms** first-to-last kernel span. The roughly 1,314.81 ms uncovered span is instrumented, not a calibrated measurement of uninstrumented Python overhead.

The following device-time buckets are exclusive. Dense projection totals include their module-local preparation kernels. Remaining attention includes output assembly, quantization and norms inside attention; external norms remain in other.

| Decode component, all 40 layers | Current GPU ms | Illustrative target GPU ms |
| --- | ---: | ---: |
| Dense attention projections | 102.03 | 25 |
| Actual sparse KV attention kernel | 7.62 | 8 |
| Indexer | 5.71 | 3 |
| Remaining attention work | 29.65 | 5 |
| All FFN work | 79.24 | 35 |
| Other: HC, external norms, output head, etc. | 43.06 | 10 |
| Engram device work | 3.52 | 2 |
| **GPU total** | **270.84** | **88** |
| **Additional non-overlapped host/IO allowance** | Not isolated without profiler perturbation | **12** |
| **End-to-end target** | **1,971 ms average benchmark decode** | **100 ms** |

These target columns are a required engineering budget, **not measured achievable speedups**. They show why small gains are inadequate. The dense attention budget is especially demanding: these projections stream several GB of weights per token, and 25 ms would require high sustained bandwidth and little avoidable work. MTP/batched verification offers another way to amortize weight reads rather than assuming a fourfold single-token kernel gain.

Within dense attention, grouped output `wo_a` alone takes **53.86 ms**; final `wo_b` 24.08 ms; `wq_b` 13.94 ms; `wq_a` 6.35 ms; window-KV projection 3.80 ms. The grouped input is `[1,1,8,4096]`, final output input `[1,1,8192]`, and query inputs `[1,1,1280]` / `[1,1,5120]`. The native tiled-matvec family accounts for 62.02 ms over 400 launches across attention modules. Output concatenation separately costs 21.45 ms over 78 launches. This points toward grouped projection/output-layout handling and weight reuse, not a faster KV attention kernel.

FFN includes 39.30 ms of routed native expert kernels, 16.29 ms across the three shared-expert projection modules, and 13.21 ms in router-module work. Other includes 23.95 ms of HC `vector_projection<64>` kernels and an 8.40 ms output-head BF16 projection. Their small-vector/control cost matters in decode even though some are less significant in prefill.

The same decode trace records 900 `hipMemcpyWithStream` calls (94.23 ms summed CPU API duration), 303 `hipStreamSynchronize` calls (35.79 ms), and 6,950 `hipLaunchKernel` calls (75.80 ms, median 3.45 microseconds). These API durations can include waiting and overlap device execution; they must not be added to GPU time. Source inspection confirms route readbacks and scalar `.item()` calls in expert dispatch. A compiled schedule must reduce these boundaries, not just compile the existing sequence of tiny operations. A launch-count design budget of roughly 1,000 device kernels/token, with far fewer blocking readbacks, would leave about 3.5 ms at the observed median basic launch-call cost; this is an illustrative CPU lower bound, not a complete overhead estimate. It requires substantial fusion/grouping versus the present 8,453 launches.

A warm GPU-only upper bound with unchanged current kernels is about 3.69 TPS, before any host/IO cost. Eliminating disk faults alone cannot reach 10 TPS. Conversely, faster GPU kernels alone cannot eliminate the large exposed gaps and repeated expert loads.

## A plausible path to the prefill target

The direct full-work schedule would need simultaneous approximately threefold reductions across most categories. That is not a credible plan based on percentage-level tuning. The larger existing architectural lever is dependency-cone suffix execution after the final global KV source at layer 20.

In this benchmark, entry to layer 21 is at **197.29 seconds**. Layers 21–39 plus final work consume another **177.19 seconds**. The existing suffix planner retains 2,432 query rows at layer 21, decreasing to 128 at layer 39: 24,320 later-layer query rows rather than 1,245,184. This is about **98% fewer query rows in that region**, not 98% less total runtime. Global state must already be correct, expert/dense setup costs persist, and smaller GEMMs can be less efficient.

Even deleting the entire later region would leave 197 seconds, still below only about 332 TPS. Therefore suffix execution is necessary-looking leverage, not sufficient proof. A conditional budget for a qualified suffix schedule is:

| Work retained | Current full-prefix portion, layers 0–20 | Required budget |
| --- | ---: | ---: |
| Attention including indexer | 67.09 s | 45 s |
| FFN | 89.51 s | 50 s |
| Engram | 5.54 s | 4 s |
| Other prefix work | 35.15 s | 20 s |
| Suffix layers and final work | 177.19 s in the present full schedule | 12.07 s |
| **Total** | **374.48 s** | **131.07 s = 500 TPS** |

This asks for roughly 1.5–1.8× improvements in most retained-prefix categories, plus a major work reduction in the suffix. It is a more plausible sketch than assuming every full-layer kernel becomes three times faster. It is still an **unverified hypothesis**. Existing suffix fidelity/replay limitations are documented in `PERFORMANCE_64K_ACCEPTANCE.md`; passing their qualification is mandatory before using this budget as a performance claim. Expert acquisition/dispatch overlap and setup costs must also fit the retained-prefix FFN budget.

## Residency, compilation and speculation requirements

1. **Establish a no-swap working-set budget.** A nominal 96 GiB expert limit does not account for all GTT, dense, KV, temporary and host allocations. Record pressure and faults over the complete request. Simply increasing the cache could worsen the observed swap growth.
2. **Measure and control blocking expert misses.** Last-step reads were still 0.425 GiB. A 12 ms exposed IO/host budget cannot tolerate repeated demand-loading of native 18.8 MB experts. Predictive prefetch/overlap, a genuinely resident hot set, or a quality-qualified compact fallback is necessary. Current failed FP2 quality screens must not be silently accepted. This is a system constraint, not evidence that all expert kernels are poor.
3. **Use a stable compiled execution schedule.** Individual kernels and some functions are compiled, but host control remains eager in important regions. Reduce repeated validation, dispatch, tensor allocation and synchronization through a measured layer/group schedule with stable workspaces. The trace does not establish that enabling generic `torch.compile` alone will do this; graph boundaries, immutable expert pointers and cache lifetimes must be handled.
4. **Evaluate MTP by accepted outputs per whole cycle.** For 10 emitted TPS, a cycle averaging three emitted tokens must finish within 300 ms, including drafting, verification, correction, expert IO and rollback. Four emitted tokens permits 400 ms. Proposal count is not acceptance. The existing warm synthetic multi-position result is not proof of this real-model budget. Strict decode and accepted-output TPS must remain separately reported.

The next large tests should qualify suffix execution and identify the fraction of real decode gaps eliminated by a resident, stable execution schedule. They should not default to another isolated 2% kernel change. If those gates cannot plausibly reach the budgets, the appropriate decision is to reuse more of the preserved fast engine's schedule or revise the memory/precision policy, rather than continue the current loop indefinitely.

## Evidence and reproducibility

- `records/checkpoint-native-64k.json`: completed benchmark, per-layer and per-step timings, IO, cache, memory, source fingerprints.
- `records/checkpoint-native-64k-manifest.json`: exact benchmark argv, revision and scope.
- `records/checkpoint-native-64k-profile.json`: completed instrumented run and profile summaries.
- `records/checkpoint-native-64k-profile-prefill-layer{2,24}-trace.json.gz`: actual bounded prefill traces.
- `records/checkpoint-native-64k-profile-decode-trace.json.gz`: actual post-64K decode trace.
- Corresponding `*-summary.json`: exclusive category/device-time accounting, kernel names, CPU-op shapes when available, module input examples and launch counts.
- `records/checkpoint-review-summary.json`: compact machine-readable result index.
- `experiments/summarize_checkpoint_trace.py`: reproducible kernel attribution through HIP launch correlation; checked with a synthetic asynchronously launched nested-scope example. Profiling labels were CPU-smoke-tested for output preservation and hook cleanup.

To regenerate a trace summary, run `python3 experiments/summarize_checkpoint_trace.py TRACE.json.gz SUMMARY.json`. Traces are Chrome/Perfetto JSON after decompression. Native FFI kernel arguments are not automatically tensor-shape records; do not infer per-expert routed dimensions where only enclosing module geometry is available.

The report is complete. The runtime's overall performance, quality, adaptive-policy and multi-stream acceptance remain incomplete.
