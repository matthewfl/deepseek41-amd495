# Profile-driven four-stream prefill work

The current objective is **1000 aggregate fresh prefill tokens/s across four concurrent 131072-token streams**, keeping current activation precision, adaptive expert policy and power mode. The earlier 1600-TPS analysis remains historical context, not the current completion gate.

The completed baseline is 401.849 TPS, or 1304.689 seconds for 524288 prompt tokens. The new target allows 524.288 seconds and needs a 2.489× end-to-end improvement. The executed arithmetic schedule requires approximately 18.416 useful TFLOPS at the target rate. This arithmetic requirement excludes codec/scalar overhead and does not itself prove attainability.

## Current evidence and next decision

The prior goal turn made concrete progress: expert roofline analysis, actual kernel wave-wait counters and the architectural report were committed. It was not target completion. The current work starts from those artifacts rather than repeating full-model runs.

A new 2-GiB checksum read reference measures 245.314 GB/s. A separate counter pass reports external-interface request bytes almost exactly equal to useful bytes. This closes an important evidence gap between payload estimates and a real large-footprint read control. It does not claim all expert traffic can achieve that rate. [Receipt](evidence/memory-roof-1000/README.md).

Source and baseline ISA inspection identify a concrete serial operand chain: compressed IQ2 codes are prefetched ahead of WMMA, but dependent sign/grid table lookups occur after the last matrix instruction and barrier. Their returned values must then be converted, scaled and rounded before LDS staging. This aligns with the measured instruction-issue and wait-count dependency activity. The next isolated candidate moves those lookups earlier while preserving the exact numerical path and matrix order. Its acceptance gates are actual pre-WMMA issue in ISA, bounded registers/no spills, exact output checks, and a material matched timing improvement. Additional register lifetimes can defeat the idea, so source intent is insufficient.

A separate read-only review assesses the overlap and persistent ready-task architecture. GPU/build work remains serialized. No full-model serving rewrite will be justified solely by a smaller instruction count or an unmeasured overlap assumption.

## Validation ladder

1. Identify a wait/dependency or traffic amplification in a real profile and baseline ISA.
2. Make a single mechanistic change and inspect generated code/resources.
3. Compare exact operator outputs and matched warm timings on uniform, skewed and disjoint expert rosters; retain losses and resource differences.
4. Integrate a qualifying change with ownership/lifecycle checks and collect an updated full-system profile.
5. Verify four fresh 128K HTTP prefills with the unchanged configuration, zero cached prompt tokens and no swap/demand-I/O artifacts. Only a measured aggregate rate of at least 1000 meets the throughput objective.

Kernel throughput improvements are intermediate evidence. The goal remains active until the final full-context result is verified.
