# BF16 operand-ring diagnostic (source prepared, not executed)

One kernel is invoked with constant or varying runtime-loaded BF16 fragments. Four A/B pairs rotate over four logical iterations, reusing the same eight independent F32 accumulators. The statically unrolled body has32WMMA, repeated1024times, equal to the original8×4096 instructions per wave. Unlike assigning a fixed pair to each accumulator, this changes each accumulator's operands on successive logical iterations. Inputs are signed BF16-exact multiples of1/16; every A/B fragment is uniform, so each matrix product adds exactly16*a*b to every output. CPU sequential accumulation checks every lane/output. These simple matrices exercise temporal sign/mantissa toggling, not arbitrary lane-wise operand entropy.

Both modes use the identical kernel and allocation. Operand register payload is4×2×16×16bits=64VGPR/thread; eight F32x8 accumulators add64VGPR/thread before compiler temporaries. Zero explicit LDS. Actual register/private/LDS usage and API occupancy are printed; disassembly must verify32WMMA per loop and no spills before interpreting performance. Ring pressure differs from the old singleton operand probe; the comparison isolates values only within this ring kernel, not between unlike resource configurations.

ABBA windows each accumulate at least600ms HIP-event time. The driver samples readable power/frequency sysfs files every50ms and timestamps output lines on the same monotonic clock. Files are read only; absence is recorded by an empty values map. Report units from sysfs ABI (power microwatts, freq1 hertz; pp_dpm_sclk text contains MHz) and do not equate sampled clock with instruction throughput. No device mode/clock changes. No global streaming, codec, or LDS/GEMM schedule is modeled; neither this nor the original constant probe establishes a universal application ceiling.

Next authorized window:

```
python3 bench/screen_raw_wmma_operand_ring.py --run --output /home/llm-server/.cache/ds41-runs/raw-wmma-operand-ring
```

The driver acquires the existing shared GPU flock nonblocking for compilation and execution, runs under GDB, and saves exact commands, compile log, output/resources and telemetry. Source preparation did not compile or execute GPU code. Compare same-mode first/last windows for thermal drift before comparing constant/varying.


## Executed receipt

Session24081 returned0 under the shared lock; GDB exited normally and all four full-output comparisons were exact. ISA contains32BF16 WMMA instructions in the loop, no scratch operations. Codeobject reports129VGPR,10SGPR,0LDS/private/spills; HIP API reports11active blocks per CU at128threads. Constant/varying use identical binary/kernel.

ABBA TF/s: constant42.7790, varying43.2969, varying43.7044, constant44.4509. Mode averages43.6149/43.5007 differ by about0.26%, while first-to-last constant rises3.91%. Thus this bounded test does not show a large throughput collapse from temporal operand toggling; it cannot resolve a subpercent toggle effect. The read-only samples rise with warmup: window-average reported power28.93/40.27/46.40/49.83W and freq1.056/1.598/1.904/2.091GHz. Sampled telemetry and kernel events differ in temporal averaging; do not claim fixed-power/fixed-clock causality. No device modes were changed. Historical singleton45.14TF/s was measured at another time/resource setup, not a matched thermal control.

All complete resource notes, ISA, timestamped output and telemetry are retained. This supports attainable high on-chip issue throughput for this simple dyadic operand pattern; it does not establish29.47TF/s attainable for actual prefill, nor a universal hardware/library ceiling.


## Counter calibration

Existing binary, no rebuild; working private AQL provider, `--pmc SQ_INSTS_VALU SQ_INSTS_LDS SQ_WAVES --kernel-include-regex operand_ring --kernel-iteration-range 1`, no selected-region flag because this binary has no SDK markers. Shared-flock session63682 returned0. Exactly one warmup dispatch collected,640waves; VALU21013120, LDS0. Thus32833VALU/wave =32768known WMMA +65fixed setup/store-address vector instructions. The repeated ISA loop has32WMMA and only scalar wait/control instructions otherwise, so the counter includes each BF16WMMA as one issued instruction, not weighted matrix operations. This validates subtracting known WMMA count from totalVALU to estimate OTHER vector instructions. It does not identify those other instructions as codec: address, conversion, packing and epilogue work also contribute. Kernel duration under this profiler run is not an unprofiled performance measurement.
