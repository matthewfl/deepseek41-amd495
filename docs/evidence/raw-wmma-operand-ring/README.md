# BF16 operand-ring diagnostic (source prepared, not executed)

One kernel is invoked with constant or varying runtime-loaded BF16 fragments. Four A/B pairs rotate over four logical iterations, reusing the same eight independent F32 accumulators. The statically unrolled body has32WMMA, repeated1024times, equal to the original8×4096 instructions per wave. Unlike assigning a fixed pair to each accumulator, this changes each accumulator's operands on successive logical iterations. Inputs are signed BF16-exact multiples of1/16; every A/B fragment is uniform, so each matrix product adds exactly16*a*b to every output. CPU sequential accumulation checks every lane/output. These simple matrices exercise temporal sign/mantissa toggling, not arbitrary lane-wise operand entropy.

Both modes use the identical kernel and allocation. Operand register payload is4×2×16×16bits=64VGPR/thread; eight F32x8 accumulators add64VGPR/thread before compiler temporaries. Zero explicit LDS. Actual register/private/LDS usage and API occupancy are printed; disassembly must verify32WMMA per loop and no spills before interpreting performance. Ring pressure differs from the old singleton operand probe; the comparison isolates values only within this ring kernel, not between unlike resource configurations.

ABBA windows each accumulate at least600ms HIP-event time. The driver samples readable power/frequency sysfs files every50ms and timestamps output lines on the same monotonic clock. Files are read only; absence is recorded by an empty values map. Report units from sysfs ABI (power microwatts, freq1 hertz; pp_dpm_sclk text contains MHz) and do not equate sampled clock with instruction throughput. No device mode/clock changes. No global streaming, codec, or LDS/GEMM schedule is modeled; neither this nor the original constant probe establishes a universal application ceiling.

Next authorized window:

```
python3 bench/screen_raw_wmma_operand_ring.py --run --output /home/llm-server/.cache/ds41-runs/raw-wmma-operand-ring
```

The driver acquires the existing shared GPU flock nonblocking for compilation and execution, runs under GDB, and saves exact commands, compile log, output/resources and telemetry. Source preparation did not compile or execute GPU code. Compare same-mode first/last windows for thermal drift before comparing constant/varying.
