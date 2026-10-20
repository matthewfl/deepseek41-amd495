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

## Follow-up: current open upstream already includes ROCm (source audit)

The pinned Spark recipe and current upstream must be distinguished. The recipe's ExLlamaV3 commit909ad856 and CUDA12.1a launch are not an AMD drop-in. However [current open upstream](https://github.com/turboderp-org/exllamav3) reviewed at **a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a** already includes ROCm build selection, hipBLAS linkage, RDNA WMMA/EXL3 GEMV and a ROCm-aware trellis quantizer. MIT license. Local source `/home/llm-server/llm-lab/src/exllamav3-quantizer-review`; no import/build/GPU run was performed. SAGE allocation/calibration remains unpublished; having the open EXL3 encoder does not reproduce SAGE.

`exllamav3/util/cuda_flags.py:HIP_EXCLUDED_SOURCES` excludes the old PTX GEMV/f16-accumulator kernel and selected M-tiled MoE units, replacing/retaining other HIP implementations. `ext.py` detects `torch.version.hip`, adds hipBLAS and requires/derives`PYTORCH_ROCM_ARCH`. `quant/quantize.cu` has an explicit ROCm optimized selection (including K2), computes dynamic LDS and rejects unsupported shared-memory capacity. Existence is source feasibility, not gfx1151 performance qualification. Do not claim that every CUDA MoE tiling feature is available on ROCm.

### Exact minimal quantizer API and storage gate

[Open quantizer](https://github.com/turboderp-org/exllamav3/blob/a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a/exllamav3/modules/quant/exl3_lib/quantize.py):

- `quantize_exl3(weight,H_data,quant_args,return_weight_q,...)` takes **F32 `[in_features,out_features]`**, unlike checkpoint row-major `[out,in]`; returns reconstructed weight, Hessian proxy error, and packed tensors.
- `quant_args` includes`K`(bitrate),`devices`,seed and regularization; optional MCG/mul1 codebooks are mutually exclusive. Half-integer bitrate requires corresponding codebook/encoder support. Use pinned source defaults and record the complete mutated args, including global scale/fallback state.
- Calibrated `H_data` contains summed input outer products`H`,sample count,device,`finalized=False` and LDL-related state. `finalize_capture_H` applies mean/damping, random signs/Hadamard and LDLQ. Gate/up may share real input statistics; down must use **its own post-SwiGLU/routing activation distribution**. Zero/no samples explicitly falls back to uncalibrated encoding; that is not acceptable evidence of adaptive calibration.
- Packed result is `trellis`,F16`suh`,F16`svh`,optional codebook markers plus required quant args. Count all stored tensors/padding/scales/metadata; do not compare nominal K alone. `trellis_words(K)=16*K` uint16 words per256weights.

One DS4 expert has3×11,796,480weights. Existing gate/up IQ2_XXS are3,041,280bytes each and down Q2_K3,870,720bytes: **9,953,280bytes total,2.25bits/weight**. EXL3 K2 raw trellises total8,847,360bytes, leaving1,105,920bytes for scales/metadata at equal storage. F16 input/output scale vectors alone total44,544bytes. That makes K2 a concrete first equal-storage candidate. A mixed2/2/2.5 allocation may also fit, but require actual packed-size accounting and held-out full-FFN error before choosing it. SAGE1.62average is not this equal-storage gate.

### Actual CPU-only preparation and feasibility limits

`adaptive/quality/exl3/prepare_expert.py` in the isolated Lucebox precision worktree exports **one official FP4 expert projection**, exactly decoding original nibbles/E8M0 scales and transposing to EXL3 `[K,N]`. It does not import EXL3, initialize CUDA, invent calibration or quantize. Actual layer0/expert29/w1 prepared successfully: `[5120,2304]`,47,185,920F32bytes, SHA256`a00c717dcf28275fc8af5a5fd00ef4d5dadeb5b66041cc09fcd6f1b54164e9b4`; source identity0ad87da003e8cce38b28875ab46e2b0a4ebdc8faf521efcf2cda550360474ef6. Samples/held-out inputs are still required before a quality run.

Current64MiB idle quantization quota cannot simply host this encoder: one5120²F32 Hessian is104,857,600bytes before weight copies and trellis scratch. `get_temp_buffers` queries architecture-specific wave scratch; fallback K2 scratch alone can exceed2GiB, optimized ROCm history still depends on resident wave count. First gate should therefore be a separately admitted offline component, querying exact scratch before allocation, not silently inserted into the live worker.

Build follow-up: use an isolated existing ROCm-PyTorch environment, pinned upstream revision,`PYTORCH_ROCM_ARCH=gfx1151`,`MAX_JOBS=32`, and record compiler/source/extension hashes. Importing EXL3 can JIT a broad extension; do not do that during model timing or pretend it is a small CPU-only import. First verify minimal trellis/decoder parity, then one real projection and full weighted FFN on request-disjoint actual calibration/current/older held-out cohorts. Measure reconstructed quality before proposing a full runtime format/engine port. Persistent restart reuse and native latency are separate gates.
