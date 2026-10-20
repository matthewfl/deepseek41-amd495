# DeepInfer: official numerical and execution references

Source reviewed: /home/llm-server/DeepInfer at774ce244b87cc0eb8d4b94ab9f5de2ab22049f01,2026-10-20. No installation or execution. Scheduler/MTP review is tracked separately.

## Immediate value to our work

This official implementation gives us another source-level reference for numerical boundaries, beyond the checkpoint's minimal inference code. We should compare our existing Python oracle against it before treating any mismatch as an expert quantization defect. This does not automatically make different kernels bit-identical.

- [linear.py](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/linear.py#L13): FP8 activation groups32, E4M3, rounded scales and packed UE8M0. apply_weight_fp8 at140-166 explicitly allocates BF16 outputs and calls DeepGEMM. Merely retaining FP8 weight values while skipping activation rounding is a different numerical profile.
- [mlp.py](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/models/v4_modules/mlp.py#L107): grouped FP8-activation/FP4-weight GEMM uses group32 scales. Gate setup requests FP32 output. Mega-MoE transforms weights once after load and can include shared experts. The original storage is released after transformed weights are cloned. FP32 gate output is deliberate; blanket removal of FP32 is inappropriate.
- [attention_backend.py](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/attention_backend.py#L26): optional fused normalization/RoPE/attention/RoPE/cast returns FP8+scales directly. The ordinary output is BF16, while attention LSE remains FP32. Optimize boundaries and traffic, preserving required precision.
- [attn.py](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/models/v4_modules/attn.py#L393): audit exact cache casting modes and storage for raw and compressed paths against our new default-off precision operators. The presence of alternative KV profiles means the selected configuration matters as much as a type's name.

## What to transfer first

1. Numerical specification and small fixtures: check FP8 scale rounding, BF16 output boundaries, gate FP32 behavior and actual cache emission against our existing oracles. Resident-expert worker has been assigned this audit. Use adversarial boundary values plus recorded activations; compare component error before full-model quality.
2. Weight preprocessing: retain our versioned immutable expert objects, with any transform performed before publication. Account simultaneous source/transformed scratch and free the retired allocation only after GPU/event leases finish. A source-based optimization must not violate pinned-memory pressure requirements.
3. Execution fusion: inspect grouped expert and shared-expert execution before adding more per-precision dispatches. Use the existing small real-shape benchmark infrastructure to estimate a meaningful gain before porting.
4. Source-aware quality attribution: compare official expert values with matched activation/cache rounding, then introduce compact experts. Keep full-network teacher-forced KL/ranks and practical answer checks as separate gates.

## Platform and serving scope

The [project README](https://github.com/deepseek-ai/DeepInfer) supports NVIDIA SM100 and Ascend950, not this AMDGPU. Published performance uses4GPUs for prefill and64 for decode, so it is not a direct target comparison. The release is offline inference and explicitly omits the production KV-cache service, disaggregation and replica load balancing. Its kernels depend on hardware-specific libraries. It is useful source material rather than a replacement we can simply launch here.

The project is Apache2.0; any actual code adaptation must retain applicable notices and audit vendored dependency licenses. No production format, cache policy or numerical threshold changed in this source review.
