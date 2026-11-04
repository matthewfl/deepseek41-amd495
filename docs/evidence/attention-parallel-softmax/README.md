# Fused parallel-softmax attention: two layouts rejected

Bench-only extracted-kernel diagnostic. The candidate preserves resident Q,
padded520-half KV stage, F16 matrix operands/exponentials, F32 online state and
output. Both headgroups produce independent LDS partial-score planes before
one barrier;512 threads each reduce one score over the original16 source-wave
order, then one half-wave/head performs16-key max/sum and parallel exponentials.
Both groups perform PV before one final barrier. Immutable index-map lookup in
each KV loader removes the separate shared row-ID handoff barrier. No global
packing/intermediate/scratch is added; some small index-map loads are repeated.

ISA verifies12 static s_barrier instructions become6: the40-stage loop changes
10→4 barriers, plus two outside. This does not establish a speedup. Exact
resource metadata (gfx1151):

| Kernel | LDS bytes | VGPR | Private bytes |
|---|---:|---:|---:|
| Padded reference |34048|163|0|
| Parallel, score stride16 |50880|143|0|
| Parallel, score stride17 |52928|143|0|

The16-key score layout transposes QK writes relative to the baseline: heads
vary by16DWORD addresses, which can collide in LDS banks. A single17-key
physical row padding tests that source-grounded issue without a geometry sweep.
It helps, but neither candidate beats the maintained padded kernel. No hardware
bank-stall counters were collected; timing alone does not prove the mechanism.

| Queries | History | Stride16 ms | Paired reference ms | Stride17 ms | Paired reference ms |
|---:|---:|---:|---:|---:|---:|
|512|65536|14.803844|10.747609|13.685753|10.754086|
|512|131072|15.564835|11.351994|14.682247|11.277053|
|2048|65536|58.259873|42.057293|55.272787|43.099853|
|2048|131072|61.564027|44.947973|57.987133|44.919373|

Full kernels timed in six alternating pairs,64MiB eviction before each timed
interval (excluded),128 raw +512 unique independently selected/sorted rows,
64 heads/D512, random Q/KV and sink-dominated heads, forward/inverse RoPE.
Every output is finite. Full candidate-vs-reference NMSE at2048/128k is1.53e-13,
maxabs4.10e-8; sampled FP64 dot/softmax/PV NMSE1.58e-8 vs reference1.57e-8.
Empty/partial raw/selected windows and disabled RoPE also pass. F32 key-sum
order changes, so bitwise equivalence/model quality is not claimed.

Reproduce either layout under exclusive shared lock (no model/backend rebuild):

```sh
flock ~/.cache/ds41-gpu.lock python3 bench/run_screen_attention_parallel_softmax.py \
  --build /home/llm-server/ds41-adaptive-runtime/build/server \
  --output /home/llm-server/.cache/ds41-runs/attention-parallel-softmax-pad17-v1 \
  --score-stride 17 --run
```

Use16 for the first layout. Sessions49391/34426 exited0. Resource extraction
used llvm-objcopy .hip_fatbin from each focused screen.o, gfx1151 offload
unbundle, llvm-readobj --notes and llvm-objdump -d --mcpu=gfx1151. Artifacts
remain beside the corresponding executable in the output directory. Static
scalar LDS load counts differ after padding (51→67); instruction counts are
not runtime traffic/stall measurements. No production patch is justified.
