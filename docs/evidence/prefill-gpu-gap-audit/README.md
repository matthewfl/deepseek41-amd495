# Full128K gaps between recorded GPU intervals

Offline actual run: `/home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1`. Reproduce with `python3 bench/analyze_prefill_gpu_gaps.py ARTIFACT --output PRIVATE.json`. One serialized owner thread366096; HTTP window/clock offset reused from existing band receipt, offset applied once to process samples. GPU intervals are globally unioned before gaps; all2,059,494gap intervals close EXACTLY to existing195.216307028s. No GPU/build/model load.

## Where the gap time occurs

Disjoint innermost owner-thread marker attribution:

| Scope | Gap seconds |
|---|---:|
|`ds4.layer_range`|146.777|
|`ds4.cohort.packed_compute`|23.036|
|`ds4.cohort.finish_member`|7.512|
|No owner-thread marker|7.429|
|`ds4.cohort.prepare_member` wrapper|5.035|
|`ds4.cohort.layer` wrapper|4.539|
|Packed allocation/build/retirement|0.718|

The first146.777s are inside the member layer execution, beyond outer prepare wrapper work. Explicit `ds4.engram.consumer_wait` intersects only3330ns of GPU gaps. This does NOT exclude CPU Engram work elsewhere, but does not support calling the151.8s prepare gap “Engram CPU lookup.” Parent/child marker intersections are separately retained and explicitly NOT additive.

Most duration is repeated millisecond-scale gaps:61,738gaps of1–10ms sum148.521s.1,897,832sub10µs gaps sum only5.385s. Fourteen gaps≥100ms sum9.478s, including initial4.940s and1.575s unmarked intervals; first packed allocation includes~526ms. These initial events do not explain the recurring bulk gap.

## Recorded neighboring kernels

These pairs identify temporal boundaries, NOT the CPU call that caused the gap:

| Previous → next | Total seconds | Count | Median gap |
|---|---:|---:|---:|
|BF16→F32 conversion → MXFP8 dequantization|85.320|37845|2.328ms|
|Copy → copy|13.171|71167|0.011ms|
|RMSNorm → RMSNorm|12.485|3915|3.780ms|
|Attention PV → MXFP8 dequantization|12.128|4540|2.723ms|
|RMSNorm → F32→BF16 conversion|9.441|1305|7.285ms|
|Indexer scorer → radix top-k|9.074|700|13.382ms|

The largest85.3s cluster is a dense-GEMM/conversion boundary, not an Engram-specific kernel boundary. The next targeted question is what the execution owner does after output conversion and before the next projection's dequantization: backend op setup/allocator calls, BLAS/runtime launch handling, explicit waits or profiler-related overhead. Kernel+marker traces cannot decide between these explanations.

## Process evidence and missing attribution

442process samples exist, covering only the later portion of the HTTP workload. For fully contained sample intervals, owner366096 runs869.987CPU-seconds over874.393wall-seconds, with0.043s runqueue delay; all436 endpoint wchans are`0` (running). This argues against owner descheduling/runqueue contention as the main explanation, but **on-CPU includes busy-polling/spinning**, not only useful graph work. Coarse intervals and endpoint wchan do not identify the thread state during any individual millisecond gap. Other threads also run concurrently; their activity cannot be charged causally to the gaps.

Both attempted CPU `perf record` captures failed255 before sampling, including software`cpu-clock:u`. The recorded error is perf access denied; current `perf_event_paranoid=2`, `ptrace_scope=1`. There are NO CPU call stacks in these receipts. SDK collection included kernel+marker traces, not HIP API trace, so no host API durations can be reconstructed from it. Profiling perturbs the workload; these gaps are not automatically removable unprofiled overhead.

## Minimal next discriminator

Before an engine rewrite, capture a short **parent-authorized CPU stack profile of the execution owner** plus HIP API durations around one steady member band, correlating the conversion→dequantization boundaries. This requires resolving the observed perf permission denial (e.g. an administrator-provided CAP_PERFMON/authorized perf configuration); no permission or system setting was changed here. If CPU sampling remains unavailable, a small existing-model-free GGML projection chain with HIP API tracing can distinguish long synchronous API calls from unexplained host gaps, but it does not prove full-server host costs. Do not rerun a4×128K prefill merely to obtain one short CPU profile.

If stacks show repeated graph/BLAS setup or stream polling, the architectural lever is reducing those per-op host round trips or retaining prepared execution plans, preserving all phase-owner fences. If they show CPU work gating GPU inputs, overlap must use independent admitted owners, not the current shared phase arena's MAX-only accounting. Neither path is established yet. Even eliminating ALL195s recorded absence would improve1350s only to1155s (~454TPS), so kernels still need substantial acceleration for1000TPS. No new kernel or overlap implementation is proposed from this evidence alone.


Superseding capability: root subsequently verified signal-based `gprofng collect app -a off -p 10` on actualGGMLQ_B with normalexit/fullbitwise/FP64checks. Therefore CPUstackprofiling no longerrequiresresolvingperfpermissions; see `docs/evidence/prefill-cpu-hip-profile-plan/README.md`. The historical perf denial remainsaccurate, but isnotacurrentblocker.
