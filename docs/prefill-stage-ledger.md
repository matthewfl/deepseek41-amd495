# Four-stream 128K prefill: stage ledger and overlap decisions

The latest completed instrumented run delivers **466.407 aggregate tokens/s**, taking **1124.101s** for four fresh131072-token prompts (524288 total, zero cached). The preceding fused-attention run was464.515TPS /1128.678s. Qualified two-span raw-ring publication removes1,394,006 kernel dispatches (2,054,710→660,704), but wall improves only1.0041×/4.578s. Copy time falls3.599s and outside-kernel time4.650s; other stage variation offsets savings. This is not a material end-to-end throughput improvement, and one adaptive multi-run comparison does not isolate its exact causal gain.

At **1000 aggregate tokens/s**, the workload must finish in **524.288s**. The remaining gap is **599.813s**, requiring **2.144×** throughput. Capacity401408×4, member rows2048, activation precision, adaptive policy and power mode remain unchanged. See the [completed ring-span comparison](evidence/four128k-ring-spans-profile/README.md). Older464/450/388TPS figures below are historical control evidence.

## Integrated changes awaiting the next full profile

The serving source now includes aligned GPU CONCAT, direct indexer-score top-k
input, direct fresh HC-collapse output, and native BIG raw-packet prefetch.
The three latter changes pass paired maintained stager checks including exact
179,138,344-byte state dumps,2048+2048+6 geometry, cache/journal/cancellation
and restart checks. The native prefetch retains the qualified private machine
code exactly and adds no workspace. Current component controls are documented
below; none replaces the466.407TPS full-run measurement. A matched fresh
four-stream128K profile is prepared at
`/home/llm-server/ds41-benchmarks/prefill1000/four128k-prefetch-copies-marker-profile-v1`.

Generic CPY specialization is deferred: the large scorer and HC-collapse CONT
callers have been eliminated, and no remaining current large eligible caller
has been established. Its default-off serving code was removed while retaining
reproducible evidence and the private patch. No CPY or FP32-HC-Lt gain is
included in this pending run.

## What the numbers mean

All bytes use decimal units. A useful dot product counts multiply-add as two FLOPs. Useful FLOPs exclude quantization decoding, softmax, normalization, padding and redundant execution. Logical bytes count operands requested by the source tiling model; they **are not measured DDR transfers**. Cache reuse can make logical rates exceed external memory bandwidth. Hardware request counters below are a separate measurement with a narrower scope.

The [same-kernel cache ladder](evidence/gcea-cache-request-domain/README.md) now measures785–807GB/s of GCEA read requests on reused data versus243.7GB/s for the large-footprint case, with all checksums exact. These counters include a cache/fabric request stream; they must not be described as independently measured external DDR bandwidth. Resident CTA subsets mean total buffer size is not simultaneous cache working set, so the observed knee does not identify a cache capacity or UMC boundary.

The full-run ledger uses one completed four-stream run. Its major-stage bytes come from explicit operand models, not multiplying model size by token count. Duration is accumulated active kernel time for that stage. FFN includes preparation/combine to match its modeled bytes. Other GPU and outside-GPU time close the wall-time ledger; their uncounted traffic and arithmetic are unknown, not zero.

## Full-run stage ledger

Current durations below come from the finalized post-optimization run. Useful dots retain the same descriptor/causal-plan census. Byte columns are **source proxies, not current measured DDR traffic**: L=legacy routed model predating packetization/changed format mix; P=representative unchanged-shape operand model; H=hybrid indexer model rebased using actual cached dispatch rectangles. Unknown other traffic is not zero.

|Stage|Current s|Wall share|Source-proxy traffic TB|Source-proxy GB/s while active|Useful TFLOP/s while active|
|---|---:|---:|---:|---:|---:|
|Routed FFN including prep/combine|437.061|38.88%|unknown|unknown|10.31|
|Dense GEMMs|257.430|22.90%|62.503|242.8|15.03|
|Attention|118.635|10.55%|unknown|unknown|6.89|
|Indexer scoring|40.951|3.64%|9.525|232.6|11.32|
|Other GPU operations|181.972|16.19%|unknown|unknown|—|
|Outside GPU kernel union|88.052|7.83%|unknown|unknown|—|
|Total wall|1124.101|100%|unknown|—|8.59 useful dots / wall|

**Do not add active GB/s or TFLOP/s, and do not sum these proxies as measured current server traffic.** Family GPU unions close within microsecond-scale overlap; global GPU union is1036.049s and outside-kernel time88.052s. Outside-kernel time can include DMA and synchronization, not automatically removable CPU work.

### Breakdown of Other GPU work

These are subsets of the181.972s Other GPU bucket, not additional time. The [prior source audit](evidence/fused64-other-gpu-audit/README.md) explains operation semantics; the current finalized trace supplies these counts/times.

|Operation family|Seconds|Fraction of full wall|Dispatches|
|---|---:|---:|---:|
|Precision/layout conversion|64.271|5.72%|236138|
|Hyperconnections|39.651|3.53%|42744|
|Copies and fills|26.783|2.38%|143521|
|Normalization|27.840|2.48%|35413|
|Selection|15.200|1.35%|6814|
|Other RoPE|3.654|0.33%|18936|
|Unclassified|4.574|0.41%|55350|

The ring change materially reduces node/launch counts but saves only3.599s copy time and4.650s outside-kernel time in this comparison. Therefore millions of tiny nodes were not the dominant unhidden wall-time cause. Kernel absence is not device idle. The HC same-call candidate failed [actual-caller numerical gates](evidence/hc-same-call-stager/README.md) and stays unmerged. A separate [scalar indexer-query audit](evidence/current-index-query-audit/README.md) bounds its already-qualified library alternative at roughly5.1s potential saving, so it is not the main1000TPS strategy.

Historical388→450TPS comparison: native FFN time falls162.776→106.509s, indexer49.560→40.733s, dense270.082→258.000s and conversion72.301→64.611s. Outside-kernel union falls195.216→92.936s; this102.281s reduction is an observed multi-change difference, not a direct estimate of output-A API savings. Attention rises148.304→150.958s. Kernel counts for native GU/down remain1305 each and QK/PV4540 each.

The preceding450TPS profile selected `DIRECT_B=true,CACHE_B=true,F16_Q=false` for700 dispatches /34.755s;92 narrower/earlier uncached M32 calls take5.250s, with other scorer variants making up the remaining0.728s. The **old22.276TB indexer proxy is historical** and must not be applied to this run. The current hybrid9.525TB proxy subtracts248 source bytes for each of51,413,778,432 actual cached rectangle pairs: cached8B keys+128B query+4B score vs uncached256+128+4. The direct M32 census yields9.501TB; the remaining0.024TB retains the legacy other-variant approximation. Fragment replication, masks, head weights and cache effects remain qualifications; these are not physical requests.

Indexer useful causal work is0.4635PF, versus0.4703PF rectangle work; the latter gives11.52TF/s in the current scoring duration. Neither includes every issued instruction. Dense contains attention projections, shared FFN, routing, HC, Engram and compressor/index projections, not one uniform BF16 matmul. Attention includes pack/QK/softmax/PV; only QK/PV are charged useful dots. The source byte proxies and stage arithmetic are preserved in [current stage-targets.json](evidence/four128k-ring-spans-profile/stage-targets.json).

## Measured small-fixture request traffic

These tests use existing model-free fixtures and the current runtime, without loading the full model. The GCEA read/write counters are converted using the independently calibrated 32-byte unit. They measure downstream requests; their equivalence to physical DDR transactions is not independently established. Each row divides **bytes and duration from the same counter pass**, which can be slower than normal execution. Do not scale these fixtures to the entire server without matching route mix and shapes.

### Routed FFN: 8192 synthetic rows, 48 native / 336 compact experts

These current measurements resolve the FFN libraries from the frozen 464.515 TPS runtime. They supersede the older fixture counter table; they do not establish the full-run mixture's bandwidth.

|Stage|Read GB|Write GB|Counter-pass ms|Useful TFLOP|Request GB/s|Useful TFLOP/s|
|---|---:|---:|---:|---:|---:|---:|
|compact_gu|10.35850|0.235764|114.8902|2.029372|92.212|17.664|
|native_gu|3.872752|0.029754|20.92776|0.289910|186.475|13.853|
|compact_down|7.519907|0.879676|64.25396|1.014686|130.725|15.792|
|native_down|0.465991|0.124875|9.78320|0.144955|60.396|14.817|
|Sum of these four samples|22.217150|1.270069|209.85512|3.478923|111.921|16.578|

The total rate divides total requested bytes by total sampled duration; it does not add rates. All fixture correctness checks passed. The read-only **245.314 GB/s** streaming reference is not a mixed read/write roof. These request counts do not prove DDR saturation or establish idle fractions. Native GU requested reads increased relative to the historical sample even while its measured duration fell; the packet loader's instruction reduction must not be described as a demonstrated traffic reduction. See the [current four-stage receipts](evidence/routed-ffn-current-bc393/README.md) for separate read/write rates, exact dispatch selection, provenance and limitations.

### Historical two-pass attention: 2048 queries, 64 heads, dimension 512, 640 attended entries

|Stage|Read GB|Write GB|Counter-pass ms|Useful GFLOP|Request GB/s|
|---|---:|---:|---:|---:|---:|
|Query pack|0.302|0.134|2.389|not counted|182.3|
|QK|1.298|0.337|14.555|85.899|112.4|
|Softmax|0.336|0.168|4.550|not counted|110.6|
|PV|1.274|0.268|11.612|85.899|132.7|

This historical table does not measure the current fused attention implementation. Total requests are **4.116 GB in 33.106 ms**, or **124.3 GB/s**. This is a late-context representative case, not the entire mixed attention schedule. Softmax and pack have real arithmetic despite no dot FLOPs being charged here. A representative Q_B counter pass subsequently measured 589.619 MB read and 134.218 MB write in 6.654 ms: 108.77 GB/s of requests and 25.82 useful TFLOP/s. This is below the streaming reference and far below the 2684.355 MB logical tiled-read estimate. Correction: exact full-symbol comparison shows all four selected serving Q_B samples use the SAME SIA1/SU32/SUM0/SUS256/MKFGSU256 implementation; prior SIA3/SUM256 prose was wrong. Actual GGML Q_B first-op control subsequently passed full67,108,864-element equality and64 FP64 samples, and measured596.473MB read/133.857MB write in6.737840ms (108.392GB/s requests,25.498TF/s) on dispatch5. Its geometry/precision/symbol match the selected serving Q_B, but legacy-pool/cache/power context remains model-free. This does not establish global dense/server DDR bandwidth. See current128k-dense-role-audit/qb-gcea-result.json. Other dense/indexer roles still require their own scope-specific receipts.

## Stage targets for 1000 aggregate tokens/s

### Architectural scope required by the measured wall ledger

The largest bucket alone cannot close the goal. With every other measured
duration held fixed, making routed FFN free would yield only763.1TPS;
making dense GEMMs free would yield604.9TPS. Doubling both FFN and dense
throughput would yield674.9TPS. Reaching1000TPS through those two buckets
alone would require7.34× their combined throughput, because the remaining
stages already consume429.610s of the524.288s target budget. These are
Amdahl calculations from this run, not predicted implementations.

Consequently the work needs improvements across matrix execution, attention,
conversion/other operations and exposed scheduling/copy service, or an
architecture that overlaps their dependencies safely. The positive aligned
CONCAT control addresses a measured copy-service seam; its22.042s packing-gap
bound is too small to be the central strategy. It should not trigger another
full20-minute run by itself. The next native-FFN investigation needs the
current post-packet-loader instruction trace rather than reusing its older
scalar-loader trace or trying another tile size without evidence.

This is a **diagnostic allocation** scaling every current stage by466.407/1000 (2.144× improvement). It closes524.288s but is not a forecast or a requirement that each stage improve equally. Useful rates exclude decoding/softmax/padding. Conditional external-byte ceilings assume the validated245.314GB/s read-stream rate were sustainable throughout each allocated stage; this is **not a proven mixed-read/write DDR roof**.

|Stage|Current s|Allocated s|Current useful TFLOP/s|Target useful TFLOP/s|Source-proxy target GB/s|Conditional external-byte ceiling TB|
|---|---:|---:|---:|---:|---:|---:|
|Routed FFN including prep/combine|437.061|203.848|10.31|22.10|—|50.01|
|Dense GEMMs|257.430|120.067|15.03|32.23|520.57|29.45|
|Attention|118.635|55.332|6.89|14.76|—|13.57|
|Indexer scoring|40.951|19.100|11.32|24.27|498.70|4.69|
|Other GPU operations|181.972|84.873|—|—|—|20.82|
|Outside GPU kernel union|88.052|41.068|—|—|—|—|
|Total wall|1124.101|524.288|8.59 / wall|18.42 / wall|unknown|not additive|

Dense's representative62.503TB source proxy exceeds its conditional29.453TB allocation; the hybrid indexer9.525TB proxy exceeds4.685TB. This only requires reducing external traffic if those source requests would otherwise reach DDR; cache hits already account for part of the difference. Current fused-attention traffic is unknown and the old34.492TB two-pass proxy must not be used. The legacy routed proxy likewise cannot establish the current external requirement. Counter domains remain unresolved and are not physical DDR measurements.

A lower-bound framework is `max(physical bytes / applicable sustainable bandwidth, executed work / applicable compute roof)`, not their sum. The applicable quantities remain unknown for several stages;18.42 usefulTF/s overall below a peak neither proves feasibility nor impossibility. Current per-stage physical-byte measurements and dependencies must precede overlap claims. See [the separate overlap plan](prefill-overlap-plan.md).

## Where DDR-to-cache overlap can help

|Stage|Work that could overlap|Dependency or resource limit|Small test / acceptance criterion|
|Routed FFN|Fetch the next K tile or independent expert tile while the current tile performs WMMA|Gate/up precedes down; register/LDS lifetimes can reduce occupancy. Additional requests cannot increase available bandwidth.|Current-shape compact/native fixtures; compare full GU+down, exact quality, request bytes, wait instructions and occupancy. A local GU win without a pipeline win does not qualify.|
|Dense projections|Library kernels already pipeline tiles; independent output groups may overlap, and bounded K tiles may be prefetched|Q_B needs Q_A; output B needs attention/output A. Whole Q_B operand set exceeds L3. Extra prefetch can evict useful tiles.|Match the serving algorithm before counters/ISA analysis. Measure cache requests and dependency stalls, then test a bounded tile schedule rather than a whole-matrix cache promise.|
|Attention|Current fused consumer already reuses each selected latent tile across QK/PV and64heads; investigate the measured selected-ID/payload/LDS dependencies.|Softmax needs full query/head scores; register/LDS state constrains further buffering. The qualified output-RoPE fusion did not improve2048-row whole-operation time.|Require a new ATT/ISA mechanism and whole-operation timing win before another buffering change. Current full attention saving32.352s is measured; eliminating a separate pass is not automatically a speedup.|
|Indexer|Reuse each loaded key fragment across heads; pipeline next keys with current dot work|Qualified current prefill now caches fragments across heads; narrower/other variants retain their existing path. Additional reuse must preserve score/top-K semantics and occupancy.|Measure the actual variant and a bounded reuse control with identical scores/selection, request bytes and full scoring time.|
|Across streams/stages|Independent stream or expert work can issue while another waits|They share memory bandwidth and compute resources; a dependent stage cannot start early. Concurrent scratch owners require separate storage and admission accounting.|Only pursue a measured idle/dependency gap. Existing attention+dense dual-queue control gave only 1.005×, so adding streams alone is not sufficient.|

GPU prefetch does not guarantee placement or residency in L3. Loading a useful future tile can hide latency; an extra cache-warming pass can instead add DDR traffic. A lack of kernel launches on a timeline and a wave waiting on memory are different phenomena. The current profile's 91.8% kernel-union coverage does not measure compute-unit utilization.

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

## Historical investigation notes

The following notes record earlier decision points; the finalized current results and remaining qualifications are in the opening ledger and comparison above.

### Actual indexer and Q_B controls

The [actual indexer receipt](evidence/indexer-prefill-counter/actual-counter.json) now covers the exact uncached F32-query scorer at 2048 queries / 65536 keys / ratio 2. It passed full finite/causal-mask validation and 64 FP64 spots. One counter dispatch took 108.993 ms, reading 36.491 GB and writing 0.537 GB of downstream requests (339.73 GB/s). This rate exceeds the streaming comparator, so the unresolved counter/cache domain prevents interpreting it as physical DDR bandwidth. It is not evidence of DDR saturation.

A [matched key-fragment reuse control](evidence/indexer-prefill-counter/cache-control-result.json) changes only the existing CACHE_B template parameter. All 134,217,728 score words match bitwise, and the FP64 spots remain exact. Initial separate-invocation event averages improve from 101.435 ms to 81.896 ms (1.24×); this is not a sustained alternating benchmark. Registers increase from 85 to 139, with unchanged LDS and zero spills. Candidate request counters, ratio-1 equality and integrated dispatcher checks subsequently passed; see the cached-control receipts. The finalized full profile reduces indexer time to40.733s. Even extrapolating this gain to all 49.56 s of indexer scoring saves only about 9.5 s of the full run, so this is a bounded component improvement, not the route to 1000 TPS by itself.

The [actual GGML Q_B receipt](evidence/current128k-dense-role-audit/qb-gcea-result.json) measures 596.473 MB reads and 133.857 MB writes in 6.738 ms: 108.39 GB/s requests and 25.50 useful TFLOP/s. Its full symbol matches the four selected serving Q_B dispatches. This matching scope does not identify every global dense symbol or reproduce the production admitted allocator/cache state. Full output equality and independent FP64 spots pass. Earlier prose claiming that these selected Q_B calls used a different SIA/SUM variant was incorrect and has been corrected against the raw receipts.

## Integrated reuse change and next instruction-level controls

The prefill-only indexer reuse policy is now built into the server and [verified through the actual GGML graph dispatcher](evidence/indexer-prefill-counter/integrated-backend-result.json). With no override the qualified shape selects `<true,true,false>`; explicit override 0 selects `<true,false,false>`. Both graph results match bitwise across all 134 million score words and pass independent finite/mask/FP64 checks. This initially validated integrated dispatch; the finalized matched profile above now supplies full fresh four-stream timing.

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

The [independent actual-GGML control](evidence/ggml-output-a-strided/README.md) passes all 16,777,216 output values and 64 FP64 spots across eight alternating processes. Whole-operation speedups are 1.375× with native graph/pool allocations and 1.491× with mapped graph/native pool. SDK confirms eight→zero hipMemcpy2DAsync calls. Actual production also has a mapped scratch pool, so these fixture times cannot be substituted for production critical-path savings. The integrated server build and actual backend oracle pass. The finalized full four-stream128K kernel/marker profile now measures the combined changes at450.375TPS /1164.114s under the original workload. The whole-run difference is multi-change evidence, not isolated output-A savings.

## Sustained dense control: placement hypothesis closed

The [Q_B workspace experiment](evidence/ggml-qb-workspace/README.md) now tests the actual GGML operation with native and locked host-mapped graph/pool owners. Real pointer attributes establish the backing; all 67 million outputs and 64 FP64 spots pass. Both arms under the production HIP/HSA runtime and SDK profiler emit the exact serving Tensile symbol. Native/mapped sustained isolated GEMMs take approximately9.055/8.955ms, versus6.3–7.4ms for initial calls. Thus the old26TF/s first-call result must not be treated as a sustained component roof or a proven missing server speedup. No causal thermal/clock explanation is established by this control.

Placement alone shows no material penalty in this matched case. A native-arena redesign is not justified. The diagnostic dense target of33.3 usefulTF/s remains an unproven allocation, not performance demonstrated by this experiment. Different roles, dependencies and inter-layer working sets still require matching scopes.

The [Q2 scale-packet control](evidence/q2-scale-packet/README.md) independently removes the trace-identified pre-matrix scale-assembly waits without changing output bits or introducing scratch. Its noisy1.018× down /1.024× whole-FFN medians do not establish a substantial gain; it is not integrated. These two controls narrow the next action: further work needs a materially different operand/decode pipeline, rather than assuming that mapped memory or those individual waits explain the remaining2.22× gap.

## Latest asynchronous-pipeline controls (2026-11-05)

The production baseline remains450.375 aggregateTPS. None of the following prototypes is enabled in serving.

The matched [asynchronous IQ2 GU trace](evidence/iq2-async-weight-ring/att/README.md) identifies direct activation-fragment VMEM waits as the largest immediate consumer stall class. A weight-only three-bank LDS ring is numerically exact but takes6.778ms against5.013ms for the qualified baseline. Producer/consumer overlap by itself is therefore insufficient. Global-scope handoff invalidations may indirectly disrupt those activation loads; their own instruction latency does not measure that downstream cost. The [independent LDS-local synchronization suite](evidence/iq2-integer-local-fence/README.md) now passes all tails, delayed producers/consumers, replays and cooperative aborts, with unchanged resources and no normal-path global-cache invalidations. A matched GU math comparison is the next causal test; the integer result supplies no speed claim.

The [fused attention packet-ownership control](evidence/ds41-union-key-first/README.md) preserves all seven numerical cases bitwise against the previous fused implementation. Spreading transposed-V stores across more LDS banks reduces the experimental consumer time materially: the matched low-union case takes5.539ms versus production5.924ms, while high-union takes6.757ms versus production5.647ms. This is a conditional small win and a loss, respectively, not a general attention optimization. It explains part of the original prototype's regression but does not support production integration or extrapolation to full-run TPS. The next attention decision must account for union-induced redundant arithmetic as well as operand delivery; additional arbitrary padding/layout trials are not justified by these results.

Benchmark build preparation now separates a frozen baseline code object, independently compiled candidate, and host harness. It is intended to avoid rebuilding unchanged template-heavy backend code for each control. Execution/ABI equivalence must pass before treating this runner as authoritative.

## Single-query attention: positive architecture control

The [single-query64-head fused control](evidence/ds41-single-query64/README.md) removes cross-query union construction and redundant union dot work while retaining one selected latent payload for both K and V and all64heads. Four parallel16-head groups each use four D-waves; this differs from the older serial-head fused implementation. The resulting kernel uses196VGPR,57,600B LDS and no scratch/spills. It does not depend on crossing an assumed192-register threshold.

All seven numerical cases pass, including raw-only, partial selected history, tails, stressed logits and sinks. Matched512-query controls compare all16,777,216 outputs plus independent FP64 spots. Low/high selected-history cases take3.695/3.537ms versus production5.956/5.718ms, respectively:1.612×/1.616× faster. Both arms exclude common Q packing/inverse RoPE. The candidate actually launches only the direct single-query consumer; legacy log field `candidate_with_GPUunion_ms` does not describe its implementation. The committed receipt explains this label explicitly.

This is a substantial whole-QK/softmax/PV fixture improvement, not yet an integrated server gain or a128K quality qualification. Applying1.61× to the profiled123.496s three-pass subtotal would save about46.8s and predict roughly469TPS if every other duration stayed fixed. This extrapolation is conditional on shape coverage, graph integration and unchanged system scheduling; it is not a measured result. Current full-run baseline remains450.375TPS and the1000TPS goal is unachieved. Actual backend oracle, context/stride/alias guards, integrated resources and full attention timing precede default enablement.


## Completed fused-attention confirmation and memory scope

The new consumer and separate inverse-RoPE kernels each ran4540times. QK/softmax/PV take123.496s in the prior profile; the new fused consumer takes81.631s plus9.455s for inverse RoPE. With14.719s Qpack and12.801s other attention, the complete stage is118.606s. Both controller and profiler exited0; all four131072-token prompts were fresh. Full JSON receipts and interval-closure checks accompany the comparison.

Useful TFLOP/s counts model dot products (FMA=2 operations), excluding codec, normalization, softmax and integer/address work. It is not a measured hardware instruction utilization or the combined GPU/NPU TOPS figure. Dense/indexer byte columns are explicitly source-operand proxies, potentially served by caches. Current physical DDR bandwidth is unmeasured. Current routed traffic is unknown because its legacy proxy predates packetization and format changes; current attention traffic is unknown because fusion changes reuse.

Memory capacity is separate from traffic. Startup weight accounting is152.130GiB including142.383GiB baseline expert payload. In the latest ring-span run, sampled optional expert-version memory peaks at3.572GiB additional. The shared execution-workspace physical ledger peaks at11.792GiB, against17.306GiB admitted capacity; the cache report is4.805GiB KV. These counters have different lifetimes/scopes and must not be blindly summed. They do not provide per-stage live-allocation peaks. Engram tables remain on NVMe. Process swap stays0 in sampled observations. Current [sampled memory accounting](evidence/four128k-ring-spans-profile/memory-scope.json) preserves raw bytes and scope.

The validated fused-attention path is now selected by the engine gfx1151 sparse-prefill default profile; an explicit `GGML_CUDA_DS41_PREFILL_FUSED64=0` retains the reference two-pass path. This default selection changes no admission or activation precision. The separately tested output-RoPE epilogue is **not integrated**: bit-identical outputs but no relevant2048-row whole-operation gain.

## Current architectural discriminators after the466TPS confirmation

The [current native GU trace](evidence/native-packet-current1024-att/README.md)
now matches the post-packet-loader production body byte-for-byte. It finds
raw packet/scale and dependent level-table waits in the LDS publication
phase; unlike compact GU, this native path lacks raw-weight register prefetch
across current matrix work. The unchanged-layout/rounding packet-prefetch
control is now integrated after instruction/resource, full-output and paired
maintained-stager gates; see [production receipts](evidence/native-raw-prefetch/README.md). Sampled waits do not establish an exposed wall-time saving.

The [indexer direct-input control](evidence/indexer-direct-topk/README.md)
passes all score/selection words, source immutability, another consumer and
capture/replay on the exact serving F32-query cached-B scorer. Removing CONT
improves complete fixture time108.428→105.272ms native and124.888→105.449ms
mapped. The production graph edit is now integrated after paired maintained
stager runs pass unchanged state/cache/journal/cancel checks and byte-identical
179,138,344-byte state dumps at supported2048-row geometry. These fixture
timings are not a server forecast. The separate [FP32 HC library
control](evidence/hc-f32-library-control/README.md) finds1.494× with identical
test outputs, but its optimistic whole-symbol saving is only11.60s and
actual-HC qualification remains open. Neither result changes the466.407TPS
full-run baseline.

The [unchanged-kernel weight-address test](evidence/iq2-gu-weight-address-alias/README.md) reduces the GU weight footprint86.5MB→338KB while preserving arithmetic, values, geometry and output. GCEA read requests fall95.6%; warm timing improves only1.112×. This does not support a2× opportunity from weight prefetch/cache residency alone in that fixed scope. It does not eliminate activation delivery or prove all production rosters equivalent.

The [global outside-kernel partition](evidence/ring-spans-uncovered/README.md) attributes the remaining88.052s by actual marker nesting. Some gaps align with source D2D copies invisible to kernel tracing; these are not automatically CPU/GPU idle. The next bounded actual-graph API trace must identify those copies before changing packing. Current attention's [ID-hoist discriminator](evidence/fused64-id-hoist/README.md) also removes a proven dependency without a reliable complete-operation gain. Single-wave wait reductions are not sufficient evidence of exposed whole-device latency.
