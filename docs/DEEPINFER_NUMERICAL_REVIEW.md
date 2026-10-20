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

## Precise fused-transform distinctions for the isolated KV operators

Resident-expert source audit at the same774ce244 commit (no DeepInfer execution):

- `tilelang_ops/fused_transform.py:CastArgs` explicitly distinguishes E4M3-scale narrowing from UE8M0 exponent rounding and can return a BF16 cast-back. `cache_common.py:V41_FP4_FORMAT` selects main compressed KV E2M1/group16/E4M3; raw MXFP8 and indexer FP4 use their own group32 profiles. The model-level “Main KV FP4” log describes compressed main KV, not a claim that raw-window KV is FP4.
- [CUDA fused_transform.py355–367](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_transform.py#L355) rounds normalized values to BF16 **before RoPE**. Its RoPE uses explicit IEEE FMA with F32 products and then BF16 rounding for the rotated components (415–420). The isolated native roundtrip operators start after native RoPE: their own BF16 input boundary does not retroactively repair an upstream F32 norm→RoPE path. This remains a separate numerical gap.
- UE8M0 rounding uses the bitwise ceil-power-of-two macro in`cuda/quant.py`, FP8amax floor1e-4 and group32. Packing scales as packedUE8M0/TMA-aligned columns is an execution layout, not an alternative logical scale policy.
- For compressed E2M1/group16 with E4M3 scales, [fused_transform.py514–532](https://github.com/deepseek-ai/DeepInfer/blob/774ce244b87cc0eb8d4b94ab9f5de2ab22049f01/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_transform.py#L514) computes `E4M3(min(max(amax,6*2^-9)*(1/6),448))`, then uses F32 reciprocal scaling before FP4 narrowing. This explicitly clamps scale range. The checkpoint's minimal inference `kernel.py` casts`amax/6` directly to E4M3 without the same explicit upper clamp. Current isolated component oracle rejects overrange scale, rather than claiming equivalence to this production clamp. Valid finite test groups used in the recorded GPU oracle lie within the common scale domain.
- E8M0's power-of-two multiplier is materialized as BF16 before quantized narrowing. Within normal BF16 exponent range that multiplication is exact scaling; adversarial underflow/overflow needs explicit fixtures. E4M3-scale paths use F32 reciprocal multiplication, so exact midpoint tests must distinguish divide versus reciprocal-multiply compiler lowering. Do not infer bit-identical production output from a shared dtype label.

The raw25,088-value and compressed71,680-value native HIP roundtrip oracles passed their independent checkpoint-equation CPU references, including signedzero, but this qualifies the **local operator**. It does not qualify DeepInfer's complete fused norm/RoPE pipeline, emitted rows, production upper-scale clamp, linear reduction order, or full-model quality. Keep source-profile identity explicit when extending fixtures. No precision flag/default was enabled by this audit.
