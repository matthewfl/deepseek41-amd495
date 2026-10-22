# BF16 vocabulary projection launch screen

AMD495/gfx1151, ROCm 7.2.4, random BF16 weights and F32 activations.
The retained sweep uses the existing production MMVF kernel with explicit
32/64/128/256-thread groups. Three sweeps reverse the order on alternating
passes; each cell is a median of seven synchronized executions after two warmups.
These timings were repeated after the CPU backend build finished. GPU execution
was serialized with `~/.cache/ds41-gpu.lock`.

| K × output rows, activation columns | Prior group | Selected group | Median-of-medians prior → selected | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 256 × 129280, 1 | 128 | 32 | 0.6917 → 0.3379 ms | 2.05× |
| 256 × 129280, 2 | 128 | 32 | 0.8908 → 0.3599 ms | 2.48× |
| 256 × 129280, 3 | 128 | 32 | 1.1691 → 0.4830 ms | 2.42× |
| 5120 × 129280, 2 | 256 | 128 | 5.8389 → 5.3577 ms | 1.09× |
| 5120 × 129280, 3 | 256 | 128 | 7.0628 → 6.0908 ms | 1.16× |

The policy is restricted to the measured BF16 vocabulary shapes on gfx1151;
other devices/shapes retain the generic policy. It changes the FP32 partial-sum
order, without changing BF16 weights, F32 activations, or F32 accumulation/output.
The largest sampled NMSE relative to the other reduction order is below 1e-12.
No extra buffer or retained decoded weights are introduced.

`correctness.log` records six production GGML graph probes (K256/5120,
columns1/2/3), all finite with sampled FP64-reference NMSE below 3e-14.
Each samples 64 output rows per activation column; it is not an exhaustive or
full-model quality comparison. Reproduce the production check with optional
benchmark target `ds41-bench-bf16-head [K] [columns]`, backed by
`bench/bf16_head.cpp`.

The sweep source and additional rejected BLAS experiments are machine-local at
`~/.cache/ds41-runs/matmul-optimization/`. Standard hipBLAS with rounded BF16
inputs did not beat the production large head: F32 output took about 47 ms,
BF16 output 7.2 ms versus 6.25 ms for the patched production graph at three columns.
Those library paths also change input precision and are not integrated.

This is a component result. It does not establish new whole-model TPS or a
2× improvement for all linear work.
