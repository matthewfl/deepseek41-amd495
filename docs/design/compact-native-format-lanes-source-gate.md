# Compact/native format lanes: source feasibility gate

Source and existing profile audit only. No implementation, build, GPU run or new serving flag. Independence alone is insufficient evidence for another concurrency experiment after the measured attention overlap regressions.

The current bulk FFN producer serializes compact GU, native GU, native hidden quantization, compact down and native down before its final combine. For authenticated immutable format-4/format-16 tables and helper-produced descriptors, compact and native paths can have disjoint output rows:

- Compact GU/down reject non-16 formats before stores or missing-weight NaN helpers (`mmb.cu:534,863`). Native kernels reject non-4 formats before corresponding helpers (`mmb-ds41-bulk.cuh:62,93`).
- The grouping helper assigns each valid token/route slot exactly one destination (`mmid.cu:195–198`). A route cannot simultaneously belong to both format families.
- Native-hidden conversion returns for nonnative and invalid IDs; it does not clear the shared hidden plane (`mmb-ds41-bulk.cuh:115–121`). Its 32-value reductions remain within a route because intermediate width 2304 is divisible by 32.
- Both lanes must join before the existing route-order F32 combine. All scratch, descriptor, immutable pointer/format and version owners must survive the join; failure/cancellation cannot retire a running sibling.

This establishes conditional dataflow feasibility, not resource complementarity. In the controlled serial trace, native/compact GU useful rates are approximately 13.37/13.70 TFLOP/s; down rates are 11.78/12.36 TFLOP/s. Native FP4 decoding also consumes VALU/VMEM work. Neither lane runs on a separate arithmetic engine. No retained profile establishes that the two can hide substantial exposed stalls for each other.

The controlled native GU/hidden/down branch totals about 55.6 ms within 329.8 ms complete FFN. Ideal free hiding gives only about 1.20x complete FFN before contention and fork/join overhead. The old full traced native family totals 96.792 seconds: deleting it entirely would raise that traced 497 TPS run only to roughly 547 TPS with all other durations fixed. That is a deletion bound, not a prediction for the current untraced 573 TPS run.

Decision: do not prioritize another format-lane overlap test on mathematical independence alone. The format split remains untested, not disproven; require a new critical-path observation or materially different resource mechanism before implementation. The current goal remains 1000 aggregate fresh TPS for four 128K streams, and this audit is not completion.

## Wave width is not a free register reduction

The production attention trace has expensive cross-wave partial-score reductions. A wider-wave redesign could change those reductions, but its input-fragment register budget must be modeled accurately. [AMD's RDNA3 WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) states that FP16/BF16 A/B fragments use eight VGPRs per lane in both wave32 and wave64; F32 accumulator fragments use eight versus four. Thus doubling each wave's K/output extent does not halve all operand storage. Inputs are also replicated across four groups of 16 lanes in wave64. This is not evidence of a throughput improvement on gfx1151; a blind wave-width switch or geometry sweep is not authorized by these observations. No new kernel was generated or timed.
