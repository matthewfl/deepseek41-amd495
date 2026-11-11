# Register-only decoder arithmetic versus matrix issue

A previously compiled control was admitted under a separately recorded, narrower question. Its original production-instruction-equivalence gate remains failed: it has 8.375 packet vector instructions per WMMA, versus 12.591 in the historical pre-selector canonical trace, and does not reproduce production dependencies. This run measures the actual diagnostic rather than calling it a production roof. No new kernel was compiled.

Both runtime arms use the same binary/kernel, varying BF16 matrix operands, 16 independent F32 accumulator vectors, 208 VGPRs, zero private storage and 55,296 bytes dynamic shared storage. The mixed arm adds register-only byte conversion, sign/scale arithmetic, BF16 rounding and observable checksums between matrix groups. There are no steady global weight loads or LDS operand refreshes. Thus it asks whether extra arithmetic is free to overlap, without pretending to model a complete decoder.

After three seconds warmup, two ABBA rounds of >=one-second GPU-event windows give:

| Arm | Mean kernel time | Mean matrix throughput |
|---|---:|---:|
| Matrix only |4.680 ms|36.72 TF/s|
| Matrix plus register-only packet |5.804 ms|29.60 TF/s|

The mixed arm takes **24.0% longer**. This falls between the predeclared <=1.10 and >=1.30 decision thresholds, so it is **inconclusive for that material-slowdown classification**. It nevertheless records a real cost for this particular independent packet, rather than demonstrating that all decoder arithmetic can overlap for free. It neither explains the full production gap nor proves a hard mixed-instruction cap.

All nine windows, including warmup, pass the unchanged mapping, full-output numerical and exact checksum checks: 2,621,440 matrix outputs and 20,480 checksums per window. Outputs are not bitwise identical to the CPU recurrence: maximum absolute error is 3.052e-5 and NMSE 3.814e-18, within the original declared tolerances. Large ULP distances near expected zero are retained in the raw log and are not hidden as exact agreement.

GDB exits normally in 11.56 seconds; binary/library/source pins and actual HIP/HSA mappings pass. Power mode is unchanged. The late whole span's sampled graphics clock is 1,907–2,005 MHz (median 1,961.5 MHz), but output lines were not individually timestamped, so this is **not per-arm clock normalization or causal cycle attribution**. Exact per-window clock coupling remains unmeasured. No serving TPS improvement follows.

The result favors keeping separate budgets for actual arithmetic, dependency delivery and synchronization. A new latency-hiding architecture still needs a demonstrated resource/ownership advantage and complete-operation timing; raw matrix TF/s cannot simply be assigned to an engine with decoder work.

## Current-baseline reconciliation

A subsequent exact c382 census finds 5.299 non-matrix vector instructions per WMMA over the current cached-selector function (4.749 in its matrix core). The plan's 12.591 comparison belongs to the older canonical decoder. The original predeclared plan is retained unchanged as historical evidence; it is not a current-production calibration. Consequently this 8.375-packet control cannot establish a roof or scaled decoder cost for the current engine. Its measured same-binary 24.0% slowdown and its predeclared inconclusive classification remain unchanged. See [current paired-K32 census](../compact-gu-k32-paired/README.md#completed-staging-trace-and-current-instruction-census).
