# Stage budgets and memory-overlap investigation

The immediate objective is to account for each stage before changing its scheduling: **duration, useful and executed work, read bytes, write bytes, and the memory domain those bytes describe**. The companion [stage ledger](prefill-stage-ledger.md) contains the measured four-stream 128K timings and target allocations. This document explains how to decide whether memory overlap can reach those targets. No new runtime optimization is introduced here.

## Workload and overall budget

### Architectural controls completed on November 5

These controls change the next investigation, not the verified server baseline:

|Control|Measured result|Decision|
|Compact GU wave-specialized producer/consumer pipeline, including batched weight and activation prefetch|Final spill-free split-consumer control remains about 30% slower. ATT confirms prefetch but shows about 18% more decoded instruction entries and 50% more fragment LDS-load entries.|Stop this implementation; reduced wait chains did not produce a faster kernel. [Trace](evidence/compact-gu-wave-specialized-probe/nt640/att/README.md).|
|Exact IQ2 expansion followed by hipBLASLt BF16-input/F32-output gate/up and canonical clamped SwiGLU|At 1024 routes/expert, compact including gather takes 2.65–2.68 ms; expanded library path takes 3.94–3.99 ms. Even excluding expansion/gather, the library pair takes 2.89–2.95 ms.|Stop this implementation; retaining expanded weights does not rescue the measured case. [Matched control](evidence/vendor-f32-gu/README.md).|
|Canonical GU weight-address alias discriminator, same data and unchanged kernel|Weight-address set86.5MB→338KB; GCEA requested reads fall95.6%, but warm timing improves only1.112×, with full outputs exact.|Weight delivery has a modest effect in this scope; this is not a2× memory-only lever or a production aliasing proposal. [Matched control](evidence/iq2-gu-weight-address-alias/README.md).|
|Neighbor-query union attention|Not yet benchmarked. It reduces repeated KV fetches but increases matrix work; illustrative 1.4× dot amplification requires over 21.27 TFLOP/s to halve QK/PV before packing/masking costs.|Collect actual long-context selected IDs, then evaluate the union sizes and an explicitly charged small control. [Design and break-even](evidence/attention-architecture-decision/union-design.md).|

The active diagnostic uses the unchanged four-stream workload with opt-in selected-ID and route-histogram capture. Its timings cannot replace the baseline. Production causal pruning implies 44 selected-ID captures (three sources per stream at 64K, eight at 128K) and 85 route histograms, not all possible layer/window combinations. Coverage is checked against the execution plan; absent pruned work is not fabricated as data. Neither eliminating all routed FFN time nor eliminating all dense GEMM time alone closes the target gap, so a successful kernel must also fit a multi-stage improvement plan.

The latest completed instrumented run processes524288 fresh tokens in1054.520seconds: **497.182 aggregate TPS**,6.60% above466.407TPS. The1000TPS target permits524.288seconds, requiring530.232seconds less wall time (2.011×). Qualified CONCAT, direct scorer/top-k input, direct owned HC-collapse result and native BIG packet prefetch are integrated. GPU union is1007.186s; outside traced kernels47.334s. Attention remains118.981s. Activation precision, adaptive policy and balanced power are unchanged. See the [completed combined profile](evidence/four128k-prefetch-copies-profile/README.md) and [current stage ledger](prefill-stage-ledger.md). Historical controls below retain their original measurement scopes.

The useful dot-product census is **9.6555 PFLOP**, or **18.416 GFLOP per prompt token**. Consequently the target requires 18.416 useful TFLOP/s averaged over the entire request. This excludes codec instructions, reductions, softmax, padding and other work; it cannot be compared directly with a vendor peak for a different datatype or instruction mix.

The checksum-validated streaming read reference is **245.314 GB/s**. Sustaining that rate for the entire target interval would transfer **128.615 TB**, or **245.314 MB per prompt token**. This is a conditional read-only reference, not a measured mixed read/write roof. The previous source-operand model totals 159.107 TB, but it counts cache-served reloads and predates the new indexer reuse and output-A conversion paths. It therefore cannot establish that the target exceeds DDR capacity. We must measure the requests that actually reach the relevant memory interface.

## The measurement contract for each stage

|Quantity|Required record|Interpretation|
|Duration|Kernel interval, stage union, and end-to-end critical-path contribution|A shorter kernel does not necessarily shorten the request by the same amount. Concurrent intervals must not be added twice.|
|Useful FLOPs|Actual shapes, row counts, routes, FMA counted as two|Measures model work; excludes padded or repeated arithmetic.|
|Executed work|Issued tile counts, tail predicates, codec and reduction instruction census|Distinguishes wasted arithmetic from poor instruction throughput.|
|Logical bytes|Read/write operand model with tile reuse and actual precision|Explains source accesses, not cache misses or physical DDR traffic.|
|Hardware request bytes|Counter name, domain, units, scope and calibration; reads and writes separately|Existing GCEA results are downstream requests. Their equivalence to physical DDR transfers remains unproven.|
|Memory placement|Actual weight, graph and scratch owners; native or locked host mapping|Fixtures must match relevant production backing. The production graph and pool include locked host mappings.|
|Resources and stalls|Registers, LDS, scratch, occupancy limits and dependency evidence|Shows whether additional buffering can hide latency without losing too much occupancy.|

For a stage, report `B_read + B_write` GB and `t` seconds first, then `(B_read+B_write)/t` GB/s and `F/t` TFLOP/s. Report bytes/token and FLOPs/token using the same token scope. Across stages, sum bytes and disjoint durations before dividing. Unknown traffic is explicitly unknown, not zero.

Selected counters already exist for routed GU/down, Q_B, indexer, query packing, QK, softmax and PV. They do not yet constitute a production-wide physical-DDR census. Remaining dense roles, conversions, normalization, hyperconnections, copies, selection and host/Engram traffic need matching attribution. Counter passes can perturb timing, so their bytes and duration must be paired; normal uninstrumented timings are retained separately.

## What overlapping DDR reads actually requires

A GPU already has many waves in flight, and matrix libraries already pipeline loads. An extra prefetch is useful only when it moves a needed future load earlier than its current issue point and the result survives until use. Loading from DDR into a cache is not the same operation as staging a tile into LDS or registers. A software load does not guarantee L3 residency or retention; the relevant cache path must be established for this GPU and mapping.

For a repeated tile pipeline, let `t_load` be next-tile service time, `t_compute` current-tile work, and `t_extra` the buffering/synchronization cost. An ideal pipeline approaches `max(t_load,t_compute) + t_extra` per tile rather than their serial sum. This is an upper opportunity bound: current kernels may already overlap most of those intervals. Double buffering also consumes registers/LDS and can reduce the number of resident waves.

At stage scale, independent work can hide latency only while total demand fits the shared resources. If both kernels already saturate DDR, overlapping them cannot increase total bandwidth. If both saturate the same matrix units, concurrency cannot manufacture additional compute throughput. A later stage whose addresses or inputs depend on the current stage cannot simply be launched early. Prefetching known weights may still be possible even when future activations are unknown, provided cache lifetime and capacity make that worthwhile.

## Independent investigations and stopping conditions

|Workstream|Concrete overlap opportunity|What could prevent it|Required evidence before integration|
|Routed expert FFN|Pipeline the next canonical weight packet/K tile while current WMMA runs; batch rows sharing an expert; schedule independent experts together|Gate/up output is needed by down; decoding/LDS dependencies or occupancy may dominate; all expert weights cannot remain cache-resident|Actual route histogram and precision mix; full GU+down correctness/timing; request bytes and issued work; resource/ISA proof that loads moved earlier. Test skewed and disjoint routes, not only uniform groups.|
|Dense projections|Tune existing library algorithms and tile pipelines; bounded independent output groups|Dependent projection chain, codec/conversion overhead, library already hiding latency, scratch allocation and mapped backing|Per-role shapes and call counts; matched algorithm/counter pass; end-to-end operation including conversion; cache/request reduction or demonstrably shorter waits.|
|Attention|Reuse a bounded selected-KV tile across QK and PV; overlap next selected payload with current tile arithmetic|Selection must produce IDs first; softmax normalization couples scores; fusion adds state/register pressure|Whole QK/softmax/PV pipeline, actual 128K schedule, output quality, bytes and resources. The qualified single-query fused implementation now improves the complete production stage; its current request bytes remain unknown. The subsequent inverse-RoPE epilogue fusion was slower in the primary matched control and is not integrated. A smaller local win alone does not qualify.|
|Indexer|Reuse loaded keys across heads and pipeline future key fragments|More registers reduce occupancy; score/top-K precision and causality must remain valid|Integrated cached-key variant already passes full score equality. Measure current variant, not the old uncached source model; remaining opportunity needs a new dependency/request profile.|
|Conversions, HC, norm, copies and selection|Remove redundant passes or fuse a producer with its consumer; submit bounded independent work ahead|Reduction barriers, producer dependencies, memory ownership/lifetime and graph semantics|Count complete reads/writes and CPU/API intervals. Preserve numerical boundaries and admission accounting. The output-A conversion change demonstrates this class can matter.|
|Host scheduling and Engram delivery|Prepare independent metadata/lookups asynchronously and submit ready work without avoidable gaps|Actual missing-data dependencies, synchronization, profiler perturbation and driver behavior|CPU/HIP/API attribution aligned with GPU trace; distinguish kernel absence from DMA activity. No assumption that all outside-kernel time is removable.|

The native FP4 packet change and indexer register reuse are examples of reducing delivery overhead without changing numerical precision. The former improves complete small-fixture FFN by approximately 1.08–1.17×; the latter cuts repeated key requests substantially but saves far less time proportionally. These results show why request-count reduction alone is not a speedup prediction.

## Turning the target into component requirements

For each allocated stage budget `t_target`, calculate:

- Required useful throughput: `F_useful / t_target`.
- Required measured request rate: `(B_read + B_write) / t_target`, retaining the counter domain.
- Conditional DDR allowance: `B_DDR <= BW_sustainable * t_target`.
- Required reuse/traffic reduction if current physical traffic exceeds that allowance.
- Nonoverlappable dependency time and resource limits, separately from transfer time.

A roofline lower bound is `max(B_DDR/BW_sustainable, F_executed/compute_roof)` for a matching scope and datatype, with additional dependencies and instruction classes accounted for. Adding those two terms assumes no overlap; taking their maximum assumes ideal overlap. Neither assumption should silently become a prediction. Across stages, only independent portions can overlap, and shared bandwidth must still balance over the full request.

The stage ledger uses a proportional budget as an initial accounting device, not a claim that every stage can attain the same speedup. Replace allocations with measured achievable bounds as controls complete. If a stage cannot meet its budget, quantify the deficit and where another stage could compensate. If the sum of defensible lower bounds exceeds 524.288 seconds, the target requires changing the execution architecture or work, rather than additional prefetch hints.

## Efficient work order

1. Freeze this completed profile as the timing baseline and reconcile its stage union with wall time. Update changed byte models before quoting current bandwidth.
2. Close missing per-stage byte/counter attribution, beginning with the largest FFN and dense roles; use random-data, production-shaped fixtures with correct route mix and backing.
3. For each proposed pipeline, identify the exact load-to-use dependency and available buffering resources. Establish an upper opportunity bound before implementation.
4. Assign independent component work against explicit budget deficits. Serialize GPU measurements with the shared lock; keep CPU/source analysis parallel.
5. Accept changes on complete operation/pipeline timings and numerical checks, then perform a full-run confirmation only when the predicted end-to-end gain justifies it.

The current evidence supports investigating overlap, but does not show that unhidden DDR latency is the main remaining bottleneck or that 1000 TPS is attainable. The next decision must come from stage-specific bytes, executed work and dependencies, not from advertised peak TFLOPS alone.
