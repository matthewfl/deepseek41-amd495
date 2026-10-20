# SAGE EXL3 Spark recipe: implications for our adaptive runtime

Reviewed 2026-10-20. Source/documentation review only; no downloaded weights, GPU execution, or independent reproduction.

## What the quality claim means

The [model card](https://huggingface.co/vcruz305/DSV4.1-Flash-1017-SAGE-EXL3-1.62bpw) reports teacher-forced agreement against the official released FP8/FP4 checkpoint: **94.52% overall top-1**, mean KL **0.0982**, median KL **0.00019**. Code is **99.08%** (answer-only **99.61%**); reasoning 96.04%, math 95.56%, general 89.94%. Thus 99% is a category result, not aggregate agreement or task accuracy. It describes a 1.62-bpw mixed-K EXL3 expert pack, approximately112.9GiB resident. SAGE itself is explicitly unpublished. These are author-reported held-out results; the card does not provide enough evaluation detail to reproduce the exact table from this review.

Our small 15-position EOS-limited screen is not the same corpus, weighting, or runtime, so its73.3% agreement cannot establish a numerical quality gap of any particular size. Their result is nevertheless a useful reason to investigate whether our compact expert baseline is unnecessarily lossy.

## Available implementation and hardware limits

The [serving recipe](https://github.com/vcruz305/DSV4.1-Flash-1017-EXL3-Spark-recipe) pins public vLLM-EXL3 and ExLlamaV3 forks. Its unified mixed-K MoE dispatch avoids launching separately for each precision group. It combines batched DSpark MTP with tuned MoE tiles and CUDA graphs. Non-routed linears retain native FP8. Cold expert aliases are file-backed and GPU-readable; this differs from our requirement for a pinned runnable baseline for every expert and asynchronous upgrades. The recipe also reports runtime nondeterminism and distinguishes kernel checks from pack-quality measurements.

[Dockerfile](https://github.com/vcruz305/DSV4.1-Flash-1017-EXL3-Spark-recipe/blob/main/docker/Dockerfile) pins plugin30e8b941376ce2d43bc8438439937c4809106635 and ExLlamaV3 909ad8564fcb9e070caca8a65d380c741681e79c. CUDA architecture12.1a, NVIDIA libraries and CUDA-specific kernels make this an architectural reference, not an AMD drop-in.

## Actions for our engine

1. Expand the official-reference teacher screen before choosing a quantizer. Use held-out code, reasoning, math and general sequences; record token counts, category weighting, thinking/answer spans, EOS boundaries, gold-token rank, KL tails, NLL and practical task scores. Compare both runtimes on identical prefixes and official logits. Do not use calibration samples as the held-out verdict.
2. Separate error sources. Test official expert values with current attention/dense paths, then compact experts with the same paths. Independently qualify official raw/compressed KV rounding and dense activation rounding already being investigated. Otherwise expert quantization gets blamed for unrelated runtime drift.
3. Inspect open EXL3 quantization/trellis machinery and mixed-K metadata as potential components. Check licenses, conversion requirements and an AMD execution route before committing to a port. The unpublished SAGE allocation/calibration procedure cannot simply be copied from this recipe.
4. Prototype on one real expert and held-out observed activations: compare our compact baseline, current idle-requantized candidate, and an available EXL3 baseline at equal total storage including scales/transforms. Measure output error, representative latency and scratch demand. Require a meaningful quality/memory improvement before implementing another full-model format.
5. Preserve the current asynchronous versioned expert design. Mixed precision should share a bounded dispatch where feasible, rather than partition every token into numerous precision-specific launches. Continue the existing batched-MTP work; distinguish accepted tokens per step from step latency.

This is evidence that very low average expert precision can preserve much more behavior than a naive uniform scheme. It is not proof that these quality numbers or NVIDIA performance transfer to our AMD runtime. No production precision, quality threshold, or memory policy was changed by this review.
