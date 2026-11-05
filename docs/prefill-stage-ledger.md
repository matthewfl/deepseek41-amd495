# Four-stream 128K prefill: stage ledger and overlap decisions

The current instrumented run delivers **388.24 aggregate tokens/s**, taking **1350.421 s** for four fresh 131072-token prompts. The previous uninstrumented result is **401.85 tokens/s**; this is not a controlled comparison. At **1000 aggregate tokens/s**, the same workload must finish in **524.288 s**. We need an overall architectural improvement of approximately **2.58×** from the profiled run, rather than another small isolated kernel improvement.

## What the numbers mean

All bytes use decimal units. A useful dot product counts multiply-add as two FLOPs. Useful FLOPs exclude quantization decoding, softmax, normalization, padding and redundant execution. Logical bytes count operands requested by the source tiling model; they **are not measured DDR transfers**. Cache reuse can make logical rates exceed external memory bandwidth. Hardware request counters below are a separate measurement with a narrower scope.

The full-run ledger uses one completed four-stream run. Its major-stage bytes come from explicit operand models, not multiplying model size by token count. Duration is accumulated active kernel time for that stage. FFN includes preparation/combine to match its modeled bytes. Other GPU and outside-GPU time close the wall-time ledger; their uncounted traffic and arithmetic are unknown, not zero.

## Full-run stage ledger

|Stage|Duration s|Logical TB|MB/prompt token|Logical GB/s while active|Useful PFLOP|Useful TFLOP/s while active|
|---|---:|---:|---:|---:|---:|---:|
|Routed FFN including prep/combine|495.854|39.837|75.983|80.3|4.5054|9.09|
|Dense GEMMs|270.082|62.503|119.215|231.4|3.8697|14.33|
|Attention|148.304|34.492|65.788|232.6|0.8169|5.51|
|Indexer scoring|49.560|22.276|42.487|449.5|0.4635|9.35|
|Modeled subtotal|963.799|159.107|303.473|165.1|9.6555|10.02|
|Other GPU operations|191.406|unknown|unknown|unknown|unknown|unknown|
|Outside GPU kernel union|195.216|unknown|unknown|unknown|unknown|unknown|
|Full wall|1350.421|at least the modeled scope above|—|117.8 modeled payload / wall|9.6555 useful dots|7.15 useful dots / wall|

**Sum bytes and durations first, then divide. Do not add active GB/s or active TFLOP/s.** Kernel families overlap by only 43 microseconds, below the precision displayed. Outside-kernel time can include DMA, synchronization and instrumentation; it is not automatically removable CPU overhead.

The indexer row corrects an earlier estimate: the actual dominant kernel uses `DIRECT_B=true, CACHE_B=false, F16_Q=false`. Its key fragments reload within the head loop, giving a 388-byte-per-rectangle-pair source model rather than the earlier cached-B model. The earlier 104–107 GB/s whole-wall logical estimate is superseded by this ledger. The 449 GB/s active indexer figure describes repeated logical loads, not a claim that DDR exceeds its measured streaming rate.

The indexer has 0.4635 PF useful causal work and 0.4703 PF rectangle work. Its executed rectangle proxy is 9.49 TF/s; neither includes every issued instruction. Dense GEMMs contain attention projections, shared FFN, routing, HC, Engram and compressor/index projections. They are not one uniform BF16 matmul. Attention includes query packing, QK, softmax and PV; its FLOPs count only QK/PV.

## Measured small-fixture request traffic

These tests use existing model-free fixtures and the current runtime, without loading the full model. The GCEA read/write counters are converted using the independently calibrated 32-byte unit. They measure downstream requests; their equivalence to physical DDR transactions is not independently established. Each row divides **bytes and duration from the same counter pass**, which can be slower than normal execution. Do not scale these fixtures to the entire server without matching route mix and shapes.

### Routed FFN: 8192 synthetic rows, 48 native / 336 compact experts

|Stage|Read GB|Write GB|Counter-pass ms|Useful TFLOP|Request GB/s|Useful TFLOP/s|
|---|---:|---:|---:|---:|---:|---:|
|compact_gu|10.089|0.236|114.328|2.0294|90.3|17.75|
|native_gu|3.346|0.032|29.973|0.2899|112.7|9.67|
|compact_down|7.537|0.880|63.010|1.0147|133.6|16.10|
|native_down|0.487|0.125|14.155|0.1450|43.2|10.24|

All fixture correctness checks passed. These rows do not approach the **245.314 GB/s** validated streaming read reference. Thus they do not demonstrate DDR saturation, and simply prefetching more bytes is not yet justified. Native GU/down achieve substantially less arithmetic throughput than compact GU/down, despite lower or similar request rates: operand decoding, instruction dependencies, LDS delivery, occupancy and padding are candidate explanations. Counters alone cannot choose between them.

### Attention: 2048 queries, 64 heads, dimension 512, 640 attended entries

|Stage|Read GB|Write GB|Counter-pass ms|Useful GFLOP|Request GB/s|
|---|---:|---:|---:|---:|---:|
|Query pack|0.302|0.134|2.389|not counted|182.3|
|QK|1.298|0.337|14.555|85.899|112.4|
|Softmax|0.336|0.168|4.550|not counted|110.6|
|PV|1.274|0.268|11.612|85.899|132.7|

Total requests are **4.116 GB in 33.106 ms**, or **124.3 GB/s**. This is a late-context representative case, not the entire mixed attention schedule. Softmax and pack have real arithmetic despite no dot FLOPs being charged here. A representative Q_B counter pass subsequently measured 589.619 MB read and 134.218 MB write in 6.654 ms: 108.77 GB/s of requests and 25.82 useful TFLOP/s. This is below the streaming reference and far below the 2684.355 MB logical tiled-read estimate. Correction: exact full-symbol comparison shows all four selected serving Q_B samples use the SAME SIA1/SU32/SUM0/SUS256/MKFGSU256 implementation; prior SIA3/SUM256 prose was wrong. Actual GGML Q_B first-op control subsequently passed full67,108,864-element equality and64 FP64 samples, and measured596.473MB read/133.857MB write in6.737840ms (108.392GB/s requests,25.498TF/s) on dispatch5. Its geometry/precision/symbol match the selected serving Q_B, but legacy-pool/cache/power context remains model-free. This does not establish global dense/server DDR bandwidth. See current128k-dense-role-audit/qb-gcea-result.json. Other dense/indexer roles still require their own scope-specific receipts.

## Stage targets for 1000 aggregate tokens/s

The following is a **diagnostic allocation**, giving every current stage the same 2.58× improvement. It closes the full time budget; it is not a forecast or a requirement that every stage improve equally. A faster FFN could buy a larger attention budget, for example. The byte columns assume today's logical access pattern remains unchanged.

|Stage|Allocated seconds|Required useful TFLOP/s|Required logical GB/s|
|---|---:|---:|---:|
|Routed FFN including prep/combine|192.511|23.40|206.9|
|Dense GEMMs|104.857|36.90|596.1|
|Attention|57.577|14.19|599.1|
|Indexer scoring|19.241|24.09|1157.7|
|Other GPU|74.311|unknown|unknown|
|Outside GPU union|75.791|—|unknown|
|Total wall|524.288|18.42 useful dots / wall|303.5 modeled payload / wall|

Required logical rates above 245 GB/s mean that **reuse in cache or fewer logical accesses is essential** if those requests would otherwise reach DDR. They do not establish impossibility because the model already counts cache-served loads. Conversely, 18.42 useful TF/s overall being below an advertised peak does not establish feasibility: stages use different instructions and compete for LDS, registers, memory and power. A rigorous lower bound is `max(physical bytes / sustainable bandwidth, executed work / applicable compute roof)`, not their sum. We do not yet have physical bytes and applicable roofs for every stage.

## Where DDR-to-cache overlap can help

|Stage|Work that could overlap|Dependency or resource limit|Small test / acceptance criterion|
|Routed FFN|Fetch the next K tile or independent expert tile while the current tile performs WMMA|Gate/up precedes down; register/LDS lifetimes can reduce occupancy. Additional requests cannot increase available bandwidth.|Current-shape compact/native fixtures; compare full GU+down, exact quality, request bytes, wait instructions and occupancy. A local GU win without a pipeline win does not qualify.|
|Dense projections|Library kernels already pipeline tiles; independent output groups may overlap, and bounded K tiles may be prefetched|Q_B needs Q_A; output B needs attention/output A. Whole Q_B operand set exceeds L3. Extra prefetch can evict useful tiles.|Match the serving algorithm before counters/ISA analysis. Measure cache requests and dependency stalls, then test a bounded tile schedule rather than a whole-matrix cache promise.|
|Attention|Keep selected KV hot across QK and PV by processing a bounded query tile through both stages|Softmax needs complete scores for that query/head; PV needs its probabilities. Whole-stage QK then PV gives a long reuse distance. Large tile state can spill.|Compare tiled QK→softmax→PV against current two-pass on the same late-context fixture. Prior fused reference was slower, so fusion is a hypothesis, not a guaranteed gain.|
|Indexer|Reuse each loaded key fragment across heads; pipeline next keys with current dot work|The current uncached-B variant reloads fragments. Register caching may reduce occupancy; precision-sensitive score/top-K semantics must be preserved.|Measure the actual variant and a bounded reuse control with identical scores/selection, request bytes and full scoring time.|
|Across streams/stages|Independent stream or expert work can issue while another waits|They share memory bandwidth and compute resources; a dependent stage cannot start early. Concurrent scratch owners require separate storage and admission accounting.|Only pursue a measured idle/dependency gap. Existing attention+dense dual-queue control gave only 1.005×, so adding streams alone is not sufficient.|

GPU prefetch does not guarantee placement or residency in L3. Loading a useful future tile can hide latency; an extra cache-warming pass can instead add DDR traffic. A lack of kernel launches on a timeline and a wave waiting on memory are different phenomena. The current profile's 85.5% kernel-union coverage does not mean compute units are 85.5% busy.

## Work order and decision gates

1. Finish matching dense and indexer request-counter measurements to actual serving variants; retain stage-specific read/write bytes and durations. Attribute remaining GPU work, especially conversions, HC and normalization, rather than silently treating it as free.
2. Use existing bounded fixtures for instruction/dependency analysis of native FFN and attention. Separate external request pressure from cache/LDS delivery and arithmetic/decoding overhead. Existing GU prefetch changes removed VMEM waits without improving the whole FFN, so do not repeat that assumption.
3. Set revised component budgets from achievable measured controls. Prioritize changes with a plausible large end-to-end effect. Even eliminating all dense GEMM time would not attain 1000 TPS; neither would eliminating all routed FFN time.
4. Implement promising scheduling/reuse changes independently, validate output/selection and adaptive precision behavior, then confirm integrated wall time. Keep balanced power mode and identical workload/configuration.

The present evidence supports targeted reuse and operand-delivery investigations. It does **not** yet prove that 1000 TPS is achievable or that DDR overlap alone will close the gap.

## Evidence

- [Completed full profile](evidence/current128k-completed-profile/README.md)
- [Corrected byte/duration ledger](evidence/current128k-traffic-durations/estimate.json)
- [Useful work census](prefill-dot-budget.md)
- [Routed FFN counters](evidence/routed-ffn-stage-counters/README.md)
- [Attention/indexer budget and counters](evidence/attention-index-stage-budget/README.md)
- [Dense shape and role audit](evidence/current128k-dense-role-audit/README.md)

- [Representative Q_B request-counter result](evidence/dense-qb-stage-counters/README.md)

## Follow-up: actual indexer and Q_B controls

The [actual indexer receipt](evidence/indexer-prefill-counter/actual-counter.json) now covers the exact uncached F32-query scorer at 2048 queries / 65536 keys / ratio 2. It passed full finite/causal-mask validation and 64 FP64 spots. One counter dispatch took 108.993 ms, reading 36.491 GB and writing 0.537 GB of downstream requests (339.73 GB/s). This rate exceeds the streaming comparator, so the unresolved counter/cache domain prevents interpreting it as physical DDR bandwidth. It is not evidence of DDR saturation.

A [matched key-fragment reuse control](evidence/indexer-prefill-counter/cache-control-result.json) changes only the existing CACHE_B template parameter. All 134,217,728 score words match bitwise, and the FP64 spots remain exact. Initial separate-invocation event averages improve from 101.435 ms to 81.896 ms (1.24×); this is not a sustained alternating benchmark. Registers increase from 85 to 139, with unchanged LDS and zero spills. Candidate request counters and the ratio-1 history check remain pending. Even extrapolating this gain to all 49.56 s of indexer scoring saves only about 9.5 s of the full run, so this is a bounded component improvement, not the route to 1000 TPS by itself.

The [actual GGML Q_B receipt](evidence/current128k-dense-role-audit/qb-gcea-result.json) measures 596.473 MB reads and 133.857 MB writes in 6.738 ms: 108.39 GB/s requests and 25.50 useful TFLOP/s. Its full symbol matches the four selected serving Q_B dispatches. This matching scope does not identify every global dense symbol or reproduce the production admitted allocator/cache state. Full output equality and independent FP64 spots pass. Earlier prose claiming that these selected Q_B calls used a different SIA/SUM variant was incorrect and has been corrected against the raw receipts.

## Integrated reuse change and next instruction-level controls

The prefill-only indexer reuse policy is now built into the server and [verified through the actual GGML graph dispatcher](evidence/indexer-prefill-counter/integrated-backend-result.json). With no override the qualified shape selects `<true,true,false>`; explicit override 0 selects `<true,false,false>`. Both graph results match bitwise across all 134 million score words and pass independent finite/mask/FP64 checks. This validates the integrated dispatch, not fresh four-stream end-to-end TPS.

The [native expert trace](evidence/native-gu-current-att/README.md) now isolates 148 complete waves of the unchanged production kernel. It identifies dependent raw FP4/scale byte loads and eight-value magnitude-table lookups before operand delivery. A bit-exact register-computed magnitude prototype removes the table loads at unchanged measured resources; whole-FFN timings decide whether it is useful. The remaining scalar packet/scale reads are a separate target: canonical contiguous FP4 bytes permit decoding eight adjacent values from one aligned code packet with one scale, rather than repeated scalar byte loads. That mapping needs its own ISA/resource and numerical proof before claiming a benefit.

The [PV attention trace](evidence/attention-pv-att/README.md) independently identifies selected-ID→KV-address→payload→LDS and probability-payload→LDS dependencies. A bounded operand-pipeline prototype is being checked against these exact sites. Its first compiled version issued some payload loads before later ID waits, causing those waits to drain earlier payload requests; source-level prefetch did not establish full overlap. Resolving all upcoming IDs before issuing payloads is the next controlled correction. No timing benefit is claimed until the emitted instruction order and whole attention pipeline are tested.

## Completed scheduling controls and implications

- **Native FP4 magnitude bit formula:** [whole-FFN ABBA evidence](evidence/native-e2m1-bits/README.md) passes all output/replay checks, with identical full output hashes. Dependent table VMEM disappears at unchanged resources, but uniform/hot/disjoint whole-pipeline ratios are 1.019× / 1.007× / 0.964×. This is not a reliable broad gain and is not integrated. The sampled table waits were not a removable wall-time fraction.
- **PV next-stage operand pipeline:** [paired attention evidence](evidence/attention-pv-prefetch/README.md) passes full output bitwise and FP64 checks. The repaired machine code overlaps payload loads with approximately 14 current-stage WMMAs, while LDS remains 18 KiB and scratch remains zero. Whole fixed attention improves 1.0564× (5.34% less time), with higher registers. This is a private fixed-shape control, not a production four-stream TPS result; broader shape/alias qualification remains incomplete.

Neither result closes the 1000 TPS gap. Next FFN analysis must quantify **executed padded work**, not only useful FLOPs: tile-rounded expert groups and early-return descriptors can make raw launch grids and useful-rate estimates misleading in opposite directions. The existing full-run counters give total/native routes but not a per-expert per-chunk histogram. Until that missing work census is closed, a low useful TFLOP/s figure alone does not establish poor matrix-instruction throughput.

## Packetized native expert loading

The [canonical native FP4 packet loader](evidence/native-packet-loader/README.md) reads eight adjacent codes from one aligned 32-bit packet, loads the shared E8M0 scale once and writes a packed LDS vector. The original eight-value magnitude table and arithmetic remain unchanged. This targets the raw code/scale and LDS instruction population identified in the native trace, rather than repeating the unsuccessful table-removal control.

Four alternating baseline/candidate runs passed all three routing rosters, graph replay checks, and identical complete 503,316,480-byte output hashes. Whole-FFN ratios are 1.088× uniform, 1.168× hot-skewed and 1.077× disjoint. The candidate is faster than both baseline processes in each roster, although clock drift remains a limitation. This is meaningful pipeline evidence, not a four-stream server throughput measurement. The guarded production patch retains the scalar path for unsupported dimensions, partial M tiles or misalignment; its integrated server build passes. Compiled guarded-resource and actual backend correctness checks are separate gates before the next server profile.

## Profile-driven output-A packing/conversion fusion

The [finalized CPU/HIP attribution](evidence/four16k-cpu-hip-completed/attribution.md) pins the largest copy boundary to grouped output-A: each of eight groups packs a strided F32 activation, then converts it to BF16. The narrow backend change uses the existing noncontiguous F32→BF16 converter directly and passes a temporary BF16 matrix descriptor to the unchanged GEMM callback. It removes the F32 pack owner and one memory pass while preserving the BF16 arithmetic boundary. Existing admission bounds remain conservative.

The [independent actual-GGML control](evidence/ggml-output-a-strided/README.md) passes all 16,777,216 output values and 64 FP64 spots across eight alternating processes. Whole-operation speedups are 1.375× with native graph/pool allocations and 1.491× with mapped graph/native pool. SDK confirms eight→zero hipMemcpy2DAsync calls. Actual production also has a mapped scratch pool, so these fixture times cannot be substituted for production critical-path savings. The integrated server build and actual backend oracle pass. A new full four-stream 128K kernel/marker profile is running to measure the combined effect of indexer reuse, native FP4 packet loading and output-A conversion fusion under the original workload; no new 128K TPS is claimed before completion.
