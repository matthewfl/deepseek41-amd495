# What the raw32 ATT capture can establish

Read-only audit of `~/.cache/ds41-runs/iq2-raw32scale-sroa-att` (candidate dispatch 8). No GPU execution or build was performed for this audit.

**This capture cannot measure GPU-global idle time or physical WMMA-unit utilization.** Its 16 decoded waves all identify CU/WGP 1, SIMD 0. The capture explicitly selected one SIMD and shader engine. The three `other_simd_se0_*.json` files are chunks of sibling memory-instruction data, not complete traces of three other SIMDs. Their observed categories are VMEM, FLAT and LDS; they do not cover sibling VALU/WMMA/SALU execution.

The SDK exporter defines an instruction record as `[time, category, stall, duration, code_line]`. For gfx10+, duration includes stall plus execution; the successful issue/execution interval is `[time + stall, time + duration)`. Wave idle is an inter-instruction gap for that wave. Another wave can execute during that gap. A sum of wave waits, stalls or idle intervals therefore is not SIMD idle, much less GPU idle.

## Local observations, not hardware utilization

`candidate-summary.json` and the accompanying analysis script preserve the calculation:

- Observed wave envelope: 3,989,817 trace cycles; at least one observed wave is resident for 3,989,748 of them. Residency does not imply execution.
- Sum of wave lifetimes: 15,958,235 cycles, illustrating overlapping waves rather than elapsed time.
- Union of non-IMMED instruction execution tokens across those waves: 1,818,082 cycles. Its complement is 2,171,735 cycles. This is a **selected-SIMD token-coverage proxy**, not a measurement of physical idle cycles. It excludes immediate tokens and cannot establish whether pipelined units remain busy after visible issue events.
- All 81,920 WMMA records have `duration - stall == 1`. Counting these visible execution events as physical matrix-unit busy cycles would misrepresent a pipelined backend.
- The separately exported EXEC timeline union is 3,564,081 cycles. It must not be substituted for the preceding token metric: they have different aggregation/representation semantics. Different category/state unions overlap and cannot be added.

These numbers do not support a GPU-wide idle percentage. Even complete coverage of this SIMD would leave other SIMD/WGP activity unobserved. The baseline and candidate captures also use different dispatch positions/cache histories; their absolute counter totals are not a controlled causal performance comparison. Independent warm matched timings remain the performance evidence (uniform 1.018x, hot 0.9925x), with no material benefit.

To answer global inactivity, separate kernel-dispatch gaps from in-kernel hardware utilization. Dispatch timestamps can establish intervals without a measured kernel, while in-kernel physical SIMD/matrix idle requires supported, explicitly defined hardware busy/active counters with adequate spatial coverage. Existing per-wave wait-cycle counters do not provide that answer. No claim is made here that gfx1151 exposes the needed counters through the installed SDK.

## Primary definitions and reproduction scope

- [SDK thread trace definitions and target selection](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/develop/how-to/using-thread-trace.html).
- [AMD explanation of RDNA single-SIMD detail and sibling memory events](https://rocm.blogs.amd.com/software-tools-optimization/thread-trace/README.html).
- [Exporter record construction](https://github.com/ROCm/rocprofiler-sdk/blob/amd-mainline/source/lib/att-tool/wave.cpp) and [decoder type definitions](https://github.com/ROCm/rocprofiler-sdk/blob/amd-mainline/source/include/rocprofiler-sdk/experimental/thread-trace/trace_decoder_types.h).
- [Viewer aggregation semantics](https://rocm.docs.amd.com/projects/rocprof-compute-viewer/en/amd-mainline/reference/views.html).

The primary source inspected is upstream `amd-mainline`, not an asserted exact source revision of the installed decoder. Its record layout was checked against the actual JSON schema. The installed decoder is `librocprof-trace-decoder.so.0.2`; actual trace command is retained in the capture's `run.sh`. The analysis script reads existing decoded JSON only.
