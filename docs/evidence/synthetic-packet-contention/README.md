# Synthetic conversion-packet sensitivity

Frozen existing diagnostic, no production edits or new compilation. GDB returned zero and the inferior exited normally under the shared GPU lock. Four alternating 300 ms windows per arm after a 1000 ms mixed-arm warmup measured:

|Arm|Median kernel ms|Useful WMMA TFLOP/s derived from median|
|---|---:|---:|
|Matrix loop, packet disabled|4.843610|35.469|
|Same matrix loop, packet enabled|6.170834|27.840|

The added packet increases latency **1.2740x** (27.40%). Both runtime arms use the same compiled kernel: 208 logical VGPR, no private storage, 55,296 dynamic LDS bytes, 80 workgroups of 256 threads, identical varying BF16 operands, 16 accumulator vectors and 20,971,520 native WMMA instructions per dispatch. The printed entropy label means packet arm here; both arms actually use varying operands. Reported occupancy API active blocks is one and is not an achieved residency measurement.

All nine executions (warmup plus eight windows) passed the independent 1024-word WMMA mapping check, all 2,621,440 finite F32 matrix output checks against the CPU recurrence within the existing strict NMSE/maxabs tolerances, and exact per-thread packet checksums. Matrix output is not claimed bitexact to the CPU recurrence; near-zero values can have large ULP distances despite small absolute errors.

This measures a **specified synthetic packet plus its checksum/control/scheduling**, not isolated VALU issue cost. The packet omits canonical codebook/parity/scale/address and memory-consumer dependencies. Its 8.375 packet VALU/WMMA is not comparable to the canonical 12.590625 whole-kernel non-WMMA population. Clocks and power were not sampled during this short run; no fixed-clock attribution or causal instruction-cycle fraction follows. Do not extrapolate this ratio into production TPS or claim a hardware ceiling.

Decision: the packet is not free alongside WMMA in this controlled workload, so a matrix-only advertised peak cannot be applied unchanged to a decoder-bearing kernel. However, this result does not identify a removable production bottleneck. Existing negative decoder-table, same-wave scheduling and cross-wave producer controls still apply. No new optimization variant is justified solely by this result.

Source generator: `bench/prepare_raw_wmma_mixed_control.py`; [scope correction](../iq2-mixed-instruction-roof/feasibility-followup.md). Raw artifact: `/home/llm-server/ds41-benchmarks/prefill1000/synthetic-packet-contention-v1`. Full-model best remains 573.333 aggregate fresh TPS; the 1000 TPS goal is open.
