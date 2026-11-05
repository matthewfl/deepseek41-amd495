# Why routed prefill is below the matrix-unit throughput

The four-stream prefill has enough routed work to use matrix–matrix operations. It is not fundamentally limited to a matrix–vector implementation. The gap between approximately 18 TFLOPS in a profiled compact gate/up dispatch and approximately 43–45 TFLOPS in the register-only WMMA control merits an architectural investigation. Neither today's library performance nor today's overhead fraction is an immutable hardware ceiling.

The requested 50 TFLOPS is used here as a hypothetical compute roof, not a measured sustained model rate. The current power mode and activation precision remain unchanged. No production kernel changes were made for this analysis.

## The actual matrix sizes and available reuse

Each expert takes width 5120, has two 5120→2304 gate/up projections, and a 2304→5120 down projection. Four 2048-token bands provide 8192 input rows and six routes per row. Balanced routing across 384 experts gives 128 rows per expert: two [128×5120]×[5120×2304] multiplies, followed by [128×2304]×[2304×5120]. Each expert therefore performs 9.060 billion useful floating-point operations, or 3.479 trillion across all experts in one full routed layer. Real routing is skewed and expert formats differ.

Dense attention projections also have substantial matrices: 5120→1280, 1280→32768, 5120→512, eight grouped 4096→1024 projections, and 8192→5120. Their input bands currently have 2048 rows per stream. Increasing their width alone has not produced a large measured throughput increase. The bottleneck cannot be explained simply as all matrices being too small.

The compact expert's three weight matrices total 9.953 MB; the native FP4 code-and-scale layout totals 18.801 MB. Including optimistic one-pass input, hidden and output traffic, the balanced 128-row expert has arithmetic intensity about 601 FLOP/byte for compact weights and 379 for native weights. A 50 TFLOPS / 200 GB/s roof has its balance point at 250 FLOP/byte. Thus compulsory traffic alone does not rule out high compute utilization. This is an ideal traffic model: repeated tile reads, codec instructions, padding and cache behavior matter. [Detailed formulas and tables](design/expert-prefill-same-precision-roofline.md).

At one row per expert, intensity falls to approximately 7.1 or 3.8 FLOP/byte. Decode is much more bandwidth sensitive; prefill and decode require different scheduling decisions.

## What the implementation already does

Routes from different streams are grouped by expert. Within each format/size class, one grid covers many experts and output tiles; it does not wait for a host launch after every expert. The GPU can already schedule blocks from different experts. Gate/up and activation are fused. The compressed-weight loop already prefetches a following K tile into registers before subsequent matrix work.

However, compact/native and large/small classes are separate launches. All gate/up work precedes the down stage. The full hidden and routed-output arrays are materialized, and weights are decoded repeatedly across output/query tiles. A single dispatch is therefore not equivalent to an efficient persistent pipeline.

## What profiling establishes

The existing four-stream 16K instrumented run took 173.028 seconds, with 147.688 seconds covered by GPU kernel intervals and 25.340 seconds outside that union. Routed FFN kernels took 61.016 seconds, dense GEMMs 35.903, attention 21.043 and other GPU kernels 29.726. Kernel presence is not proof that matrix units are busy. Conversely the uncovered interval is not all removable host dispatch cost. [Full profile](prefill1600-current-profile.md).

Three new bounded counter processes used the existing frozen 8192-row mixed-format operator, with no model loading or rebuild. They ran under the shared GPU lock and completed normally. The selected kernel is only the large compact gate/up projection; these are not counters for the entire runtime. The fixture predates the production 65-row large-kernel threshold; balanced 128-row groups are unaffected, while skewed small groups are outside this selected-kernel scope.

| Counter / resident wave-cycle ratio | Uniform | Hot/skewed | Disjoint stream experts |
|---|---:|---:|---:|
| Waiting for anything |49.32%|50.08%|49.58%|
| Waiting for instruction issue |42.18%|40.95%|41.95%|
| Waiting for LDS instruction issue |0.128%|0.160%|0.121%|
| Wait-count dependency counter |18.76%|18.58%|19.16%|
| Barrier counter |7.20%|7.89%|7.24%|
| Instruction-fetch counter |2.59%|2.62%|2.63%|

These counters overlap, come from separate passes, and count wave activity rather than exclusive GPU wall time. They must not be added, converted to predicted speedup, or labeled "DDR stall percent." The installed SDK leaves descriptions blank for the last three raw counters; their names indicate dependency classes but do not identify which cache level or instruction caused the wait. Requested active-instruction counters were silently omitted on this target; their absence is recorded, not interpreted as zero activity. [Raw receipts and summary](evidence/moe-overlap-audit/summary.json).

Earlier counters give further discriminators: approximately 12.59 other vector instructions per known WMMA instruction, about 58% GL2 request hits in balanced routing, and about 10 GB of external-interface request traffic versus 2.044 GB of unique compact gate/up weights. The latter is not calibrated DDR-controller traffic. LDS bank conflicts were only about 0.24% of indexed-active cycles. The kernel allocates 256 VGPR/thread and 55,296 bytes of LDS, with no spills. This limits residency and the ability of other waves to hide dependency latency. A previous smaller-tile experiment increased theoretical occupancy without improving speed, so occupancy alone is insufficient.

The strongest current diagnosis is a combination of operand/codec instruction overhead, dependency waits and limited latency hiding. We have not isolated how much is avoidable DDR latency versus cache/LDS delivery, matrix dependencies, address generation or decoding. There is no evidence for a single 32-TFLOPS-equivalent idle hole that a new launch policy automatically removes.

## An architecture worth testing

Use a bounded device work queue of ready (expert, route tile, projection tile) tasks. Combine matching experts across streams as today. Schedule independent experts while another task awaits operands, with a staged compressed-weight/activation pipeline. Publish completion for an expert's gate/up tiles and make its down tasks ready promptly, keeping the hidden slab recently cached. Retain immutable route rosters and leases on the chosen resident weight versions throughout each task.

This is a substantial change in scheduling and operand delivery, rather than a few tile constants. Its value must be demonstrated against the existing grouped grid: a persistent queue by itself creates no additional weight reuse when each expert already has one 128-row tile. It may also consume registers, cache capacity and issue slots that reduce performance.

A fully fused expert cannot simply keep everything in LDS. A 128×2304 BF16 hidden tile is 576 KiB, and its F32 down output is 2.5 MiB, whereas one workgroup has at most 64 KiB LDS. Many gate/up producers feed many down consumers. A practical pipeline therefore needs global scratch/cache handoff or smaller coordinated slabs. Recomputing gate/up for each down tile would multiply work and defeat the purpose. Avoid spinning global barriers in oversubscribed grids: consumers must not occupy all resources while producers are unscheduled. Use ready-only tasks with acquire/release publication, or retain a kernel boundary where that is simpler and faster. Preserve the existing precision edges and ordered route reduction.

DDR-to-cache prefetch can hide latency and improve temporal locality. It cannot increase sustained DDR bandwidth or make a matrix fit into cache. The GPU reports 2 MiB L2 and a 32 MiB L3 entry; neither accommodates all expert weights. Prefetch should therefore follow bounded tiles, not eagerly pull entire future experts and evict current operands. The steady-state lower bound is the maximum of compute time and actual memory-traffic time when they overlap, plus dependencies that cannot be hidden—not their unconditional sum.

## The next discriminating experiments

1. Establish the sustained large-footprint read roof in the current power mode, and correlate external-interface traffic. Compare cache-resident and rotating operands at the exact GEMM shapes. Existing payload/time measurements are not a DDR roof.
2. Correlate the current gate/up ISA with the measured issue/dependency counters. Separate codec/address instructions, waits and matrix issue. Compare a weight-only streaming control with the complete same-format kernel; report actual traffic and useful versus issued operations separately.
3. Test one expert-tile pipeline with a bounded ready queue and staged operand delivery on random data. Compare ordinary grouped dispatch against pipelined dispatch at identical shapes, rosters, precision and output checks. Include uniform, skewed and disjoint experts. Require a material component gain before a serving rewrite; report any losses as well.
4. Only after a local win, integrate a bounded hidden-slab schedule and measure the full runtime. Kernel launch removal and cache reuse must be shown in a trace, not assumed from source fusion.

The 1600-TPS target needs about 29.47 useful TFLOPS averaged across the complete executed model schedule. At a hypothetical 50-TFLOPS roof this is about 59% of peak, before accounting for codec/scalar work and non-dot phases. This is not ruled out by the ideal expert roofline, but it requires broad improvements beyond expert scheduling alone. The best completed four-by-128K result remains 401.849 TPS. No new full-model performance result or goal-completion claim is made here.
