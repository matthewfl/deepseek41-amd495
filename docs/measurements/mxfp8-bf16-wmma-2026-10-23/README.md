# Native MXFP8 → BF16 WMMA bounded screen

The on-the-fly BF16 WMMA loader is rejected for performance. All nine shape/width cases passed their independent numerical checks, but took 3.7–9.1 times the existing native MXFP8 kernel time. No production dispatch or arithmetic changed.

## Method

`bench/mxfp8_bf16_wmma.cpp` uses native 264-byte/256-value MXFP8 blocks, decoding exact BF16 weight bits in registers. It rounds F32 inputs to BF16, accumulates in F32, and pads the token dimension to16. The fragment layout follows the MIT Gufo `src/models/minimax_h3/dense.hip` BF16 kernel; the native row-blocked weight loader is new. The source retains Gufo's MIT notice. No persistent decoded weights, model payload, or checkpoint conversion is used.

Actual projection geometries are Q_B (K1280, M32768), O_A (eight groups, K4096, M1024, permuted input), and O_B (K8192, M5120). Each tests q2/3/5 with random physical native blocks. A full host scan first verifies every decoded nonzero weight is finite, exactly BF16 representable, and BF16-normal. Unsupported ranges reject instead of silently rounding.

The baseline is actual GGML native MXFP8 matmul with production decode overrides. Both paths use HIP graph replay, eight warmups,100 repeats per measurement, and two alternating measurements. GPU/build work held the shared exclusive GPU lock. Hardware: gfx1151 Radeon8065S. Raw results are in `results.log`.

## Results

Milliseconds, range over the two alternating measurements:

| Shape | q | Existing native | Fused BF16 WMMA |
|---|---:|---:|---:|
| Q_B | 2 | .211–.215 | 1.105–1.130 |
| Q_B | 3 | .213–.227 | 1.090–1.112 |
| Q_B | 5 | .289–.295 | 1.087–1.103 |
| O_A | 2 | .113–.120 | 1.029–1.029 |
| O_A | 3 | .159–.166 | 1.045–1.048 |
| O_A | 5 | .244–.251 | 1.089–1.100 |
| O_B | 2 | .210–.217 | 1.299–1.300 |
| O_B | 3 | .240–.249 | 1.313–1.321 |
| O_B | 5 | .291–.317 | 1.322–1.335 |

Independent F64 dot products decode weights separately and use BF16-rounded inputs for the WMMA oracle. Across all nine cases, WMMA/reference NMSE is <=4.29e-10, comfortably below this experiment's1e-6 criterion. Native/F64 NMSE is <=1.07e-13. BF16-input versus F32-input reference NMSE is1.78e-6–5.41e-6; this is an arithmetic difference, not a model-quality result. No real-input or end-to-end quality qualification is claimed.

The initial version stopped at O_A on a self-imposed1e-11 oracle tolerance; that tolerance was unnecessarily stricter than the existing1e-6 component criterion. One bounded followup removed per-value float range fallbacks and completed all cases. It improved Q_B modestly but did not change the conclusion. Compiled code has no spills; the native row layout requires repeated decode/fragment construction in the K16 loop and still generates substantial execution-mask/control instructions. This rejects this loader, not every possible BF16 WMMA design. Existing Q_B q3 already reads its43.25MB payload at approximately191–203GB/s, leaving a limited bandwidth-only ceiling.

## Reproduction

Use a compatible existing backend build containing `ds41-bench-mxfp8-partition`; the helper reads its Ninja link command and links those existing libraries without modifying that build. Only this standalone TU is compiled.

```sh
flock /home/llm-server/.cache/ds41-gpu.lock python3 bench/run_mxfp8_bf16_wmma.py \
  --backend-build /home/llm-server/ds41-adaptive-runtime/build/server \
  --output /home/llm-server/.cache/ds41-runs/mxfp8-bf16-wmma-repro
```

The helper was Python-compiled after generalizing the paths; the recorded screen used the same compile/link/run operations with fixed local paths. No additional GPU run was performed merely to retest path handling.
