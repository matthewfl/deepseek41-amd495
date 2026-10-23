# DSpark reference and scheduler audit

Read-only audit on 2026-10-23, for the single-stream, greedy, 64K-context
speculation investigation. This records verified facts and remaining parity
questions; it does not establish official-reference forward parity.

## Paper versus the current controller

[DSpark, arXiv:2607.05147](https://arxiv.org/pdf/2607.05147), §3.2 and
Algorithm 1 (pp. 6–8), calibrates conditional confidence using sequential
temperature scaling: held-out cumulative-prefix calibration error selects
one temperature per depth. Its scheduler allocates verification prefixes
across active requests using survival estimates and a hardware throughput
curve, stopping at the first non-improving extension.

The production adaptation in §5.2 (pp. 15–16) explicitly removes that stop
for uneven hardware cost curves. It uses predictions from two steps earlier
to determine capacity, isolating that decision from current candidate
realizations. Appendix A explains why unrestricted retrospective selection
using current candidate-dependent confidence can bias stochastic output.
Consequently, comparing only Algorithm 1's stopping rule misses the paper's
production design. [Source](https://arxiv.org/pdf/2607.05147).

Our [controller](../runtime/src/common/adaptive_spec_width.h),
`next_width_cost_aware` around line 290, evaluates every width from two through
the proposal and maximizes expected commits divided by estimated step cost.
It does not stop at the first decline and does not evaluate width one in that
loop. Additional periodic probes, near-tie exploration and an optional maximum
width guard can override the immediate argmax. Cost estimates and acceptance
statistics are learned online; this is a per-request width controller, not a
global allocation across requests.

`observe_confidence` around line 467 and `confidence_scale` around line 500
maintain per-depth prediction/acceptance EMAs and apply bounded ratio scaling.
That is not sequential temperature scaling and has no held-out cumulative-ECE
qualification in this audit. Confidence must be checked against actual
acceptance under our quantized target and greedy policy before assuming it
prices additional candidates correctly.

For one deterministic greedy stream, a complete search across the small width
set can be useful when measured costs are uneven. The stochastic selection-bias
argument does not itself demonstrate a greedy scheduling bug. Greedy correctness
instead depends on verification against the same target argmax and correct
prefix commit/rollback. Future stochastic support would require a separate
causality and distribution audit; current candidate-dependent retrospective
selection has not been shown to satisfy either paper scheduling construction.

## Current checkpoint and verified artifact preservation

The reference inspected was the downloaded **DeepSeek-V4.1-Flash-1017** source,
`~/llm-lab/models/DeepSeek-V4.1-Flash-1017/inference/model.py`, not an older DS4
implementation. Its local source identity records Hub commit
`1bae0e1088993b9b82de08f59de5be5a34e42170`.

The artifact inspected was the server-owned
`state/prepared/e5dfeb3dfd5d252fd28da07ca39023f6f27dd1baf8a9d6a7c70f72e80ad8b22e/ds41-mtp-native-v1/model.gguf`.
CPU comparisons against the corresponding official safetensors payloads verified:

| Artifact | Comparison scope | Result |
| --- | --- | --- |
| `dflash.fc.weight` | All official `mtp.0.main_proj.weight` FP8 codes and E8M0 scales, unpacking native MXFP8 layout | Exact |
| `dflash.hidden_norm.weight` | Official `mtp.0.main_norm.weight` BF16 bytes | Exact |
| `output_norm.weight` | Official `mtp.2.norm.weight` BF16 bytes | Exact |
| `dflash.dspark.markov.w1` | Official `mtp.2.markov_head.embed.weight`, 66,191,360 BF16 bytes | Exact |
| `dflash.dspark.markov.w2` | Official `mtp.2.markov_head.head.weight`, 66,191,360 BF16 bytes | Exact |
| `dflash.dspark.confidence.weight` | Official `mtp.2.confidence_head.proj.weight` BF16 bytes | Exact |

The 79 artifact tensors comprise 25 F32, 20 BF16, 25 MXFP8 and nine MXFP4
tensors. This audit did **not** independently byte-compare all 79 tensors or
every expert. The converter's expert path preserves official FP4 codes/scales
by nibble rearrangement; that code inspection is weaker evidence than a full
artifact comparison. See [converter](../runtime/tools/ds4_mix_converter/ds4_mix_converter.cpp),
`write_native_fp8` and the `draft_preparation` expert branch.

## Feature alignment and remaining numerical gaps

The official `Transformer.forward` around line 1269 captures HC means before
the attention of target layers `[37,38,39]`. Artifact metadata specifies
post-layer capture IDs `[36,37,38]`. The fused verifier captures HC means after
the corresponding FFNs, before the next layer, matching that boundary for
these target layers. No off-by-one error was identified.

The official confidence head uses the HC-collapsed state before output
normalization, concatenated with the previous token's Markov embedding.
The runtime retains a separate `confidence_out = final_2d` before RMSNorm in
[deepseek4_graph.cpp](../runtime/src/deepseek4/deepseek4_graph.cpp), around line
16370. The Markov chain uses the corresponding previous-token embedding.
Runtime sigmoid output is an intentional probability transform of the reference
confidence logit, not evidence that its checkpoint weight was requantized.

Two differences still need controlled numerical evaluation:

* Both draft context-projection graph builders add feature RMS normalization
  **before** `main_proj` (around lines 15918 and 16250). Official
  `DSparkBlock.forward_embed`, around line 1131, has no such normalization.
  The runtime comment justifies it using an older ROCmFP4 overflow problem;
  the current matrix is native MXFP8. Exact scale invariance does not establish
  parity in finite precision, with RMS epsilon and activation quantization.
* The native MXFP4 matrix-vector route selects `vec_dot_mxfp4_q8_1` in
  [mmvq.cu](../runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmvq.cu), around line 34.
  Official `linear`, around line 181, quantizes activations to FP8 for FP4
  weights. Other dispatch shapes require their own checks. Preserved expert
  weights therefore do not establish equivalent activation numerics.

No CPU or GPU full-draft forward comparison against the official implementation
was performed in this audit. The useful next evidence is same-input draft
intermediate parity, confidence calibration on reached depths, and measured
accepted tokens per total speculative-round time. Preserving weights, matching
feature boundaries, and improving throughput are separate claims.
