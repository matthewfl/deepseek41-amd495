# One bounded BN32 existing-engine experiment

Outcome: **no demonstrated whole-pipeline gain; inconclusive as a regression**. Do not integrate or tune further from this result. A short independent CPU compilation overlapped some of the GPU run, so differences of a few percent are not attributable to geometry. No serving/model-level claim.

This reuses the maintained actual GGML bulk operator fixture from `../prefill-ffn-four-chunks-2026-11-04/`. All three rosters use E384, D5120, H2304, six unique routes/query and distinct canonical compact IQ2_XXS GU/Q2_K down payloads. Four512 versus packed2048 includes grouping, quantization, activation, combine, input packing and output scatter under HIP capture. No model weights or full server loaded.

The single private variant changes the small-tile descriptor BN64 to32, compact GU from BM64/BN64/WTM16/WTN32 to BM128/BN32/WTM16/WTN32, and compact down from BM128/BN64/WTM32/WTN32 to BM128/BN32/WTM16/WTN32. Native inactive launch geometries are adjusted to interpret the same descriptors; **native/mixed formats were not qualified**. Big tiles and all five existing compiler feature flags remain unchanged. No main source/library mutation.

| Active small kernel | Baseline VGPR/LDS/private | BN32 VGPR/LDS/private |
|---|---|---|
| GU | 176 / 27648 / 0 | 124 / 41472 / 0 |
| Down | 176 / 27648 / 40 | 83 / 23040 / 40 |

No SGPR/VGPR spills reported for the variant. The GU LDS increase can offset register reduction; resource metadata alone does not establish occupancy or codec bottlenecks.

| Roster | Prior frozen upstream packed ms | BN32 packed ms | BN32 split ms |
|---|---:|---:|---:|
| Uniform | 110.257797 | 112.937439 | 381.566559 |
| Common hot skew | 130.224518 | 132.186279 | 428.573914 |
| Disjoint stream96 | 125.432434 | 130.979828 | 124.143600 |

Variant split versus packed full outputs and graph replay were bitwise equal for every roster (NMSE/maxabs0). This is an internal split-reference comparison, **not** a direct saved upstream-output comparison; no native-rounding equivalence claim. Allocations/scratch and capture node counts unchanged. Warm2, seven alternating samples, discard first2, median5. GPU lock held only for bounded test, then released.

Reproduce private build and bounded run (explicit GPU scheduling required):

```sh
python3 bench/build_prefill_ffn_bn32.py --build /home/llm-server/ds41-adaptive-runtime/build/server --baseline-lib /home/llm-server/.cache/ds41-runs/prefill-four-chunks/lib --output /home/llm-server/.cache/ds41-runs/prefill-four-chunks-bn32
python3 bench/run_prefill_ffn_four_chunks.py --lib-dir /home/llm-server/.cache/ds41-runs/prefill-four-chunks-bn32/lib --output-dir /home/llm-server/.cache/ds41-runs/prefill-four-chunks-bn32/run --run
```

Resource metadata extracted from private object `.hip_fatbin` with clang-offload-bundler target `hipv4-amdgcn-amd-amdhsa--gfx1151`, then `llvm-readobj --notes`. `build.json` records exact commands, source and binary hashes; raw result and selected metadata accompany this note. Avoid treating the prior sequential baseline as a synchronized A/B.
