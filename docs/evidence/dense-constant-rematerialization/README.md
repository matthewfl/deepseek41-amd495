# Dense rematerialization: genuine redundancy, insufficient measured ceiling

Source/profile-only continuation after the scalar index-query audit. No implementation, build or GPU run. Current full profile has254.0195s dense GEMM and64.1222s conversions; symbol populations are not per-role timings.

## Actual constant-weight ownership and reuse

Current `ggml-cuda.cu:2663–2708` allocates a temporary BF16 weight plane **inside each MXFP8 GEMM operation**, exactly decodes the immutable source weight with `ggml_get_to_bf16_cuda(GGML_TYPE_MXFP8)`, converts the input when needed, executes GemmEx, then optionally promotes BF16 output back to graphF32. The higher-dimensional generic matmul loop also invokes this operation for output-A groups. Pool reuse caches physical allocation capacity; it does not memoize weight contents, so another invocation decodes again.

The existing `ggml_cuda_mul_mat_bf16_shadow` (`:3963`) only admits qualified Qwen IQ4_NL/Q6_K/Q5_K shapes; MXFP8/DS41 is explicitly outside its type/shape predicate. `mmb.cu`'s retained shadow map therefore does not eliminate these conversions. No resident MXFP8 dense BF16 shadow owner was found in the serving path. Dense weights are static model tensors; adaptive expert publication changes expert GU/down descriptors, not these dense constants. A dense cache key would use model/source owner identity+address+shape/device, not per-sequence expert precision epochs.

Cohort prepare still visits member attention graphs separately. A single current layer's constant weight may therefore be converted repeatedly across four members. A transient per-layer immutable BF16 owner could avoid some repeated conversion while retaining existing GEMM inputs/output precision. That is an actual redundancy, not an authorized new cache. It would need typed physical tickets, source lifetime, last-GPU-use retirement, model-teardown ownership and shape/stride validation, without displacing mandatory arenas or borrowing credits twice.

## Measured ceilings and bytes

The **entire** current MXFP8→BF16 weight-decoder population is68,111calls /17.777568s. Perfectly removing every one cannot save more than17.78s (~1.58%wall), before owner/lookup overhead. A hypothetical four-member reuse cap is smaller (~13.33s if all decodes were fourfold and removable, which is not established; packed FFN/tails/other scopes differ). This cannot produce >50s by itself.

Prepared model descriptors list330 static main-layer MXFP8 tensors,6,836,715,520elements. Complete BF16 shadows add13,673,431,040B (12.734GiB) **in addition to** original7,050,362,880B MXFP8 storage if existing native/q1 paths remain. Do not call the expansion delta the incremental cache cost. Permanent shadows would consume most of the existing16GiB inference promise before stager/KV/arena/opaque obligations, so they are not admitted. Largest layer shadow sum is649,068,544B at layer14 (Engram included); layer1 is638,582,784B, common full layer~334MB. A bounded one-layer shadow is a more plausible ownership scope, but no physical-capacity/performance result is claimed.

Other current conversion symbols:

| Population | Calls | Seconds | Can a constant-weight cache remove it? |
|---|---:|---:|---|
|MXFP8 weights→BF16|68,111|17.777568|Potentially part/all within cache scope|
|BF16→F32 result promotion|76,147|15.151153|No; separate graph result boundary|
|generic F32→BF16|40,352|14.036398|No; varying activations|
|vector F32→BF16|36,591|13.273228|No; varying activations|

These four sum60.238s; all other conversion variants account for the remaining~3.884s. Even deleting every conversion is only64.122s. Removing >50s would require eliminating nearly all of this population, including required activation/result edges; no source-supported contract-preserving design or positive control demonstrates that. F32 result promotion after a BF16 GEMM is exact, but downstream F32 RMS/RoPE/HC/QAT/sampling consumers cannot simply be relabeled BF16. Shared input conversion may repeat across Q_A/KV/compressor or shared gate/up consumers; a bounded graph-local BF16 activation view could share equivalent conversions, but new lifetime/owner proof and actual role attribution are required. It does not justify subtracting the full27.31s activation population.

## Why this is not evidence for a faster dense engine

Largest current BF16 Tensile symbol costs70.571s but mixes Q_B and Engram, while other large symbols mix Q_A/outputA/outputB/KV/router/shared roles. Selected ordinary projections already achieve~17–22 useful TF/s; aggregate254s includes34.832s skinnyF32 HC and6.113s scalar index query. Do not infer a universal inefficient14TF/s engine from their mixture.

Prior matched controls are explicit negatives: `docs/prefill-bf16-lt-screen.md` (Lt sameBF16AB/BF16CD/F32acc), `docs/evidence/ck-wmma-dense` (v1/v3 actual shapes), `docs/evidence/ggml-qb-workspace` (native vs mapped actual whole operation), and exhaustive outputB/sharedGU rocBLAS/Lt studies referenced by the role audit. Q_B N2048→8192 gave no2× rate gain; outputB only~1.06× in matched controls. A previous26TF first burst was not a sustained roof; production-matched Q_B subsequently sustained~9ms with the same symbol/runtime in both placement arms. Output-A strided conversion is already integrated and is not rediscovered here.

Saving >50s from dense compute would require a substantial demonstrated faster operator or eliminating real useful work, not constant-weight conversion caching. No already-validated alternative in these artifacts establishes that gain. Conclusion: keep the modest per-layer constant-conversion reuse as a future bounded cleanup option; **do not implement it now as a >50s architectural strategy or repeat closed GEMM/placement sweeps**. Current evidence does not supply a material new dense candidate.
