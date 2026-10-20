# EXL3 K2 on actual expert3/13 calibration

The existing open EXL3 ROCm quantizer produced a promising local result: **59.4% lower heldout weighted-FFN NMSE while using10.65% less encoded storage** than our canonical IQ2XXS/IQ2XXS/Q2K expert. This is one expert and four heldout activation rows from two requests, not full-model quality approval or a performance result. No candidate was published into the native runtime; its existing local/global quality gates remain unchanged.

| Measure | Current compact expert | EXL3 K2 |
|---|---:|---:|
| Encoded bytes including EXL3 safetensors headers, scale tensors/markers and runtime arguments |9,953,280|8,893,464|
| Full weightedFFN NMSE, current decode arithmetic |0.11421734|0.04636488|
| Full weightedFFN NMSE, current prefill arithmetic |0.11391724|0.04636488|
| Gate projection NMSE, decode comparison |0.07171380|0.01980626|
| Up projection NMSE, decode comparison |0.07311681|0.01984229|

Isolated EXL3 down-projection error on canonical hidden input was0.03256188; accumulated routed hidden error was0.01430734 before its FP8 activation boundary. Error is sum-squared-error divided by summed reference energy, not an average of individual row ratios.

Both heldout requests improved:

| Request hash | Current decodeFFN NMSE | EXL3FFN NMSE |
|---|---:|---:|
|6262952440189544165|0.15357104|0.03123799|
|15626709696502477035|0.10569966|0.04963894|

All four heldout rows improved, but errors vary substantially. EXL3 per-row NMSE was0.00170/0.09198 and0.01627/0.07990 at actual positions81/113. A few good rows do not establish robust model quality.

## Data, arithmetic and stored artifact checks

The actual native server's frozen export selected layer3/expert13 automatically. Strict loading accepted20content-distinct rows from nine training and two heldout request identities; source preparation selected12training and4heldout rows while preserving both heldout identities. There is no synthetic fallback. The three source matrices are official packedFP4/E8M0 weights expanded exactly through the existing native codec primitives, checked BF16-representable, and transposed once into EXL3K×N layout. Actual source identity is0ad87da003e8cce38b28875ab46e2b0a4ebdc8faf521efcf2cda550360474ef6.

Upstream EXL3 a3bfbfd0d3c0cea67815146a19fcd2bb3f84709a, clean/unmodified, ranK2 for all three projections without uncalibrated fallback. Gate/up Hessians use actual official-FP8-dequantized input activations. Down uses actual source-reference SwiGLU/clamp/routing-before-down BF16/FP8 hidden activations, not the gate/up Hessian. H is a CUDA-device F32 sumXTX with sample count; upstream finalization normalizes it. Calibration did not use heldout rows.

Each serialized projection is2,964,184B. Reloading all three actual safetensors artifacts through upstream `LinearEXL3.get_weight_tensor` reproduced the evaluated reconstructed matrices **bitwise**, including stored FP16 scale/transform vectors. The quantizer's pre-storage F32 reconstruction was not substituted. Its small extra storage-rounding NMSE was~2.7e-7.

The FFN evaluator is a scalar CPU **weight-only proxy** using existing officialFP8 activation quantization/BF16 output/clamped SwiGLU/routing helpers. It is not a claim that direct EXL3 transformed GPU GEMM has identical reductions. The incumbent comparisons separately reproduce current Q8_1 decode and BF16-MMB prefill arithmetic. Therefore this experiment compares complete local numerical paths; it does not isolate weight encoding from activation/reduction/routing differences. Source-reference expert outputs are conditioned on actual native-runtime input activations, not hidden states from a full official-model execution. No sequence/top1/chat-quality or TPS claim follows.

## Reproduction and retained evidence

Persistent private artifact directory: `cache/quality/exl3-actual-l3e13-equal-storage`. It contains all three encoded artifacts, source-bound manifests, reconstructed evaluation matrices, actual derived traces, serialized-reload checks, logs and results. Weights/activations are not added to Git. [Committed evidence](../records/exl3-actual-l3e13-equal-storage.json) includes hashes for every artifact and detailed per-request/per-row errors.

The source toolchain is `adaptive/quality/exl3` in the EXL3 calibration worktree, with exact commands in `ACTUAL_COHORT_GATE_REVIEW.md`. Quantization uses the isolated ROCm environment and sharedGPU flock. All three quantization processes and the reload/evaluation processes exited normally; GPU was released. Upstream JIT regenerated its extension in separate processes; only the final reload extension binary hash was retained, so no identical-SO claim is made across those processes. Source revision, architecture/environment, encoded content and reconstruction hashes are retained.

This justifies investigating upstream EXL3 ROCm kernel integration as an additional codec. It does not justify bypassing native publication, older-cohort nonregression, sequence sentinels, memory admission or rollback. A direct-kernel numerical/performance qualification and broader request-separated expert/sequence evaluation remain necessary.
