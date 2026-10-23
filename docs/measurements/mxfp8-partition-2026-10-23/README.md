# Native MXFP8 q5 partition screen

The paged chronological graph sets `projection_columns=4`. Before the proposed
change, `ds4_projection_part_columns` expands F16 to eight and ROCmFP4 to sixteen
columns but leaves native MXFP8 at four. Thus a five-token target verification
reads each MXFP8 projection matrix twice, with separate four- and one-column
operators, despite the backend's existing exact native five-column kernel.

The proposed change expands MXFP8 projection parts to eight, matching the
existing backend limit; no decoded weight cache, activation rounding, data
format change or vendor GEMM is introduced. Widths two/three/four stay on their
existing kernels. The special two-row/one-block q5 schedule is already present
in the backend and is now reachable from these paged q5 projections.

`ds41-bench-mxfp8-partition` uses random resident weights/activations at three
actual model shapes, production calling-thread TLS, and real GGML graphs. Four
alternating 100-execution pairs per shape compare split4+1 with single5. No full
model was loaded. The build and GPU execution held the exclusive shared GPU
lock; other agent GPU work completed before this run.

| Five-column operation | Split4+1 median ms | Single5 median ms | Speedup |
| --- | ---: | ---: | ---: |
| Query B, 1280→32768 | 0.453494 | 0.284259 | 1.595× |
| Output A, 8×(4096→1024), permuted activation | 0.315098 | 0.223197 | 1.412× |
| Output B, 8192→5120 | 0.462665 | 0.299867 | 1.543× |

All output values matched independent q1 graph execution bit for bit for both
partitions. An additional independent F64 oracle manually decodes E4M3/E8M0
bits and sums random F32 activations for eight rows per group and all five
columns; sampled NMSE stayed below 1.4e-13. No quality threshold was relaxed.
This is an operator screen, not an integrated graph metadata/workspace or full
model qualification. The existing MXFP8 output fixture and paged wide-MTP
fixture should pass before integration, then a frozen strict-greedy full-model
comparison should verify token equality. Wider packed-prefill callers also
need their existing workspace/graph tests.

The sum of three measured component savings is about 0.424 ms per layer.
Multiplying that by the number of layers is illustrative only: these probes do
not establish the resulting server latency or explain the entire q5 penalty.
The q4-versus-q3 verification gap has no native-MXFP8 dispatch cliff: both are
native F32 kernels, and the backend threshold is eight columns. Previous
isolated sweeps put q4 near 0.224 ms versus q3 near 0.191 ms on Query B; that
alone does not explain the observed roughly 50% whole-round cost increase.

Raw measurements are in `results.log`. Reproduce with the optional benchmark
target, while holding `/home/llm-server/.cache/ds41-gpu.lock` for builds and GPU
execution. The standalone source includes full-output equality and sampled F64
assertions; its target explicitly enables assertions in release builds.
