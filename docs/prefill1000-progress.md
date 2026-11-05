# Profile-driven four-stream prefill work

The current objective is **1000 aggregate fresh prefill tokens/s across four concurrent 131072-token streams**, keeping current activation precision, adaptive expert policy and power mode. The earlier 1600-TPS analysis remains historical context, not the current completion gate.

The completed baseline is 401.849 TPS, or 1304.689 seconds for 524288 prompt tokens. The new target allows 524.288 seconds and needs a 2.489× end-to-end improvement. The executed arithmetic schedule requires approximately 18.416 useful TFLOPS at the target rate. This arithmetic requirement excludes codec/scalar overhead and does not itself prove attainability.

## Current evidence and next decision

The prior goal turn made concrete progress: expert roofline analysis, actual kernel wave-wait counters and the architectural report were committed. It was not target completion. The current work starts from those artifacts rather than repeating full-model runs.

A new 2-GiB checksum read reference measures 245.314 GB/s. A separate counter pass reports external-interface request bytes almost exactly equal to useful bytes. This closes an important evidence gap between payload estimates and a real large-footprint read control. It does not claim all expert traffic can achieve that rate. [Receipt](evidence/memory-roof-1000/README.md).

Source and baseline ISA inspection identify a concrete serial operand chain: compressed IQ2 codes are prefetched ahead of WMMA, but dependent sign/grid table lookups occur after the last matrix instruction and barrier. Their returned values must then be converted, scaled and rounded before LDS staging. This aligns with the measured instruction-issue and wait-count dependency activity. The next isolated candidate moves those lookups earlier while preserving the exact numerical path and matrix order. Its acceptance gates are actual pre-WMMA issue in ISA, bounded registers/no spills, exact output checks, and a material matched timing improvement. Additional register lifetimes can defeat the idea, so source intent is insufficient.

A separate read-only review assesses the overlap and persistent ready-task architecture. GPU/build work remains serialized. No full-model serving rewrite will be justified solely by a smaller instruction count or an unmeasured overlap assumption.

### Early-lookup result: rejected after measurement

The first implementation moved the loads but introduced one register spill, so it was not timed. The targeted refinement retained half scales and losslessly packed metadata into unused grid-byte bits. It matched the baseline's 253 logical VGPR, 55,296-byte LDS and zero spills. Generated code confirmed the lookup loads actually moved before WMMA. Exhaustive metadata checks and complete BF16 hidden outputs passed.

Despite that, uniform GU regressed from 2.704520 to 3.097439 ms and hot GU from 7.111680 to 8.230760 ms. A single diagnostic counter pass showed 39.27% more VALU instructions, 10.75% fewer instruction-issue waits, but 26.38% more wait-count activity. These are raw counters, not wall-time fractions. The result rejects this implementation: moving one wait earlier is insufficient when maintaining its live payload adds instruction/dependency work. No production change was made. [Evidence](evidence/iq2-early-lookup-halfscale-measured/README.md).

The non-FFN audit located real redundant query/context promotion and packing, but even eliminating all conversion, copy and Qpack time from the traced run would give under 1.10× overall. It is deferred as a supporting improvement, not pursued as the primary path to 1000. [Materialization audit](evidence/four-stream-prefill/cohort2048-marker-profile-v2/producer-consumer-materialization-audit.md).

### Operand and instruction attribution

The ablation passed independent full-output and per-stage checksum checks. Full GU took2.939ms, versus1.876ms when real operands were loaded into LDS once and reused through the same80-stage matrix loop. That preloaded loop achieved25.76TFLOPS, substantially below the register-only control. Registers differ253 versus184; these times cannot be subtracted into an exact delivery cost. The delivery-only checksum control was4.499ms and includes substantial diagnostic work. [Ablation evidence](evidence/iq2-gu-ablation/README.md).

One j-outer LDS-fragment prefetch candidate preserved bits and register counts and performed the intended code motion, but regressed about2–3% in both full/preloaded tests. It was rejected without a geometry sweep. [Result](evidence/iq2-gu-ablation/jouter/summary.json).

Advanced Thread Trace then successfully captured and decoded actual baseline instruction activity. Its largest two wait sites occur before WMMA, after code/scale loads and before half-scale packing. This reveals a stronger operand-preparation dependency than source-level prefetch alone suggested. The next audit targets those exact machine-code dependencies. [Instruction trace](evidence/iq2-gu-att/README.md).

The traffic audit also corrected an earlier attribution:7.927GB of logical activation reads plus2.044GB unique weights nearly matches10.030GB external requests. Comparing requests to weights alone does not establish weight rereading. [Traffic audit](evidence/prefill-gu-counters/traffic-decomposition-audit.md).

The completed336-expert address-reuse control keeps weights, input values, output bits, geometry and arithmetic identical, changing only source row addresses. Its226,492,416 output bytes match exactly. Scattered versus all-one-row inputs measured97.708 versus94.381ms across ABBA windows, only1.035×, despite external-interface requests dropping9.934→4.644GB (53.25%) in a separate two-dispatch counter pass. The control improves both cache/address reuse and broadcast/coalescing, not just residency. This rejects external-request byte volume alone as the dominant limit for this workload. Raw artifacts: `/home/llm-server/.cache/ds41-runs/iq2-activation-working-set`.

The instruction audit traced the two leading ATT waits to a half-register dependency: a pending memory load writes one half of a VGPR, while a scale-packing operation needs its other half. Waiting on the whole register drains next-packet memory work before WMMA. The raw32-scale control initially exposed a compiler array-promotion defect: optimized IR retained six local allocas, causing40bytes private scratch. A value-only control-flow repair removed all six. The rebuilt kernel removed the premature waits but incurred one real register spill. Rather than rejecting solely on metadata, a bounded complete timing measured the actual tradeoff: exact outputs,1.0177× uniform and0.9925× hot—no material gain. [Qualified result](evidence/iq2-raw32scale-sroa-measured/README.md).

A follow-up ATT capture confirms the leading waits actually disappeared, while LDS/WMMA instruction sites now dominate the sampled stall list. This does not mean device idle time fell equivalently: other waves can already hide an individual wave's waits. Independent warm timings, not summed decoder stalls, decide whether to integrate. [Follow-up trace](evidence/iq2-raw32scale-sroa-att/README.md).

The next architecture control widens each expert query tile128→256 at genuinely256/512 routed rows per expert, to amortize decoding work. It holds the accumulator/LDS geometry budget and tests contiguous expert input gathering explicitly. Primary timing includes gather+GU; current fixed-BN128 larger-batch results do not test this change. No server rewrite is justified until a material operator gain is measured.

That control is now complete: exact BF16 outputs and packed inputs passed, with zero private scratch. Gather+GU improved1.154× at256 routes/expert and1.123× at512. Valid counters show43.30% fewer VALU instructions with unchanged WMMA and LDS instruction counts. The result supports codec amortization but is insufficient to justify a substantial wider-band serving rewrite by itself. Compiler-array lowering and genuine register-spill issues were repaired within the same candidate, with failed intermediates retained. [Wide-tile evidence](evidence/iq2-wide-gu/README.md).

The next architectural assessment concerns concurrent independent kernels. Current member preparation serializes streams, and flat throughput from a larger single GEMM does not establish whether a memory-heavy attention operation and a compute-heavy projection can usefully overlap. A bounded standalone serial-versus-concurrent control with separate owners and a validating trace must precede changes to serving scheduling or memory admission. Co-residency and shared memory/register limits may prevent useful overlap; it is a hypothesis to measure, not an assumed speedup.

That control completed with exact standalone/serial/concurrent outputs. Serial39.195ms versus concurrent38.994ms is1.005×, no material gain. Separate queues genuinely overlap QK with Q-B, but the kernels slow under contention. No serving concurrency rewrite is justified by this pair. [Overlap evidence](evidence/attention-dense-overlap/README.md).

A subsequent QK instruction trace identified synchronous packet-completion and repeated selected-ID waits. A raw-register next-tile prefetch plus ID-hoisting control preserved all score/output bits, used no scratch and retained the same occupancy bound. The actual rotated machine-code loop performs the intended overlap, but QK improves only1.050× and full attention1.015×. This is retained as a bounded small result, not integrated or treated as target progress in serving TPS. [QK trace](evidence/attention-qk-att/README.md), [qualified prefetch result](evidence/qk-raw-prefetch/README.md).

These results motivate broader hardware-utilization measurements before more instruction rearrangements. AMD's current ROCm Compute Profiler documents gfx1151 hierarchical rooflines and GCEA memory-arbiter busy/stall, DRAM read/write and bank metrics. A local user-space tool setup is in progress; no new system package, driver, power or precision change is requested. Installed raw counter definitions will be matched to the tool's documented formulas and actual availability before drawing saturation conclusions. [AMD GCEA reference](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.14.0/conceptual/rdna/gcea.html), [supported profiler hardware](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/quick-reference/rocprofiler-compute-at-a-glance.html).

The same instruction-level profiling now covers the existing winning rocBLAS Q-B projection at32768×2048×1280. Its largest sampled stall is a global-load completion wait immediately before LDS staging and WMMA; resources are256VGPR,50KiB LDS,128threads and no scratch. The capture has an unattributed cutoff warning, so completeness and any whole-device idle interpretation remain unresolved. This extends the investigation beyond MoE without repeating library tuning. [Dense projection trace](evidence/dense-qb-rocblas-att/README.md). The [ATT coverage audit](evidence/iq2-att-coverage/README.md) explicitly distinguishes sampled wave waits from GPU-wide idle; missing issue tokens do not establish idle matrix hardware.

## Calibrated memory-arbiter discriminator (2026-11-05)

The local Compute Profiler3.9 CLI recognizes gfx1151, but collection hit a library-discovery problem. Direct collection with the already working SDK7.14 succeeded after respecting GCEA's two-counter slot limit. No runtime, clock, precision or power change was made.

The eight-expert baseline GU control reports159,231,872 DRAM read bytes and8,116,576 write bytes in2.3894ms (~70.0GB/s combined). Separate passes report SARB stalled0.517% and starving96.63%. Crucially, the same counters on the existing2GiB streaming read control report2,148,059,648 read bytes, only0.0268% above expected, at240.45GB/s; SARB stalled59.82% and starving37.10%. This calibrated contrast supports an upstream delivery/issue limit rather than saturated DRAM for this small GU grid. SARB BUSY alone is not a saturation metric: even the read-roof control reports only11.10%.

GU emulated LDS counters report73,728 conflict events versus28,237,824 indexed-active events. This low ratio does not support a major bank-conflict explanation, but these are per-SIMD emulated counters, not a calibrated physical LDS utilization percentage. The [address audit](evidence/iq2-gu-lds-address-audit/README.md) retains explicit32/64-bank service alternatives rather than importing CDNA lane-phase rules into gfx1151.

All selected outputs/checksums still pass. These profiles cover eight experts, first selected dispatch, not the whole336-expert run or full model; multiple counter passes have different instrumented durations. Raw artifacts and failed overfull-group/tool attempts are retained at `~/.cache/ds41-runs/compute-gu-gcea`. Next discriminator: matched full/preloaded GU LDS issue waits and SDK-derived LDS latency, with actual counter semantics checked before any scheduling change. Serving throughput remains401.849TPS and the1000TPS goal remains unverified.

The same discriminator now covers the full336-expert scattered-input control:10.027GB DRAM reads+0.237GB writes in106.717ms (~96.18GB/s); separate-pass SARB stalled0.214%, versus59.82% on the calibrated streaming roof. Full226MB hidden output equality passes. This extends the non-saturated-DRAM evidence beyond the small grid; it remains a synthetic operator fixture, not model-wide attribution. [Full-roster counters](evidence/full336-gu-gcea/README.md), [calibration and tool failures](evidence/gu-gcea-calibration/README.md).

Matched full/preloaded counters show LDS issue waits0.124%/0.819% of reported wave cycles and SDK-derived LDS latency60.889/82.116 units. Emulated indexed-active events are exactly4×LDS instruction counts, so they must not be treated as physical bank-busy percentage. [LDS dependency evidence](evidence/gu-lds-latency/README.md). Additional wave counters report issue waits38.69%/51.18%, wait-count events24.23%/13.71%, and barrier events7.43%/6.38% on the raw wave-cycle basis; barrier/wait-count unit assumptions remain uncalibrated. These are overlapping wave observations, not additive wall fractions or proof of matrix idle. [Barrier/issue evidence](evidence/gu-barrier-waits/README.md).

The engineering implication is to prioritize the matrix/LDS instruction schedule and useful work per issued instruction, rather than assume that a disk/DDR preloader or padding change recovers the missing throughput. A further counter pass or kernel change must distinguish mandatory matrix-pipeline occupancy from avoidable dependency waits; aggregate issue waiting alone cannot do that. Current evidence does not justify a producer/consumer engine rewrite, redundant-barrier removal in production, or a claim that50TF/s real quantized GEMM is attainable. No new candidate was integrated from these profiles.

## Validation ladder

1. Identify a wait/dependency or traffic amplification in a real profile and baseline ISA.
2. Make a single mechanistic change and inspect generated code/resources.
3. Compare exact operator outputs and matched warm timings on uniform, skewed and disjoint expert rosters; retain losses and resource differences.
4. Integrate a qualifying change with ownership/lifecycle checks and collect an updated full-system profile.
5. Verify four fresh 128K HTTP prefills with the unchanged configuration, zero cached prompt tokens and no swap/demand-I/O artifacts. Only a measured aggregate rate of at least 1000 meets the throughput objective.

Kernel throughput improvements are intermediate evidence. The goal remains active until the final full-context result is verified.
