# Numerical freedom after the warm expert trace

## Validation scopes for the HC reassociation experiment

The later HC diagnostics demonstrate why three checks must remain distinct.
For identical operands, operator oracles must still verify codec reconstruction,
row mapping, masks, bounds and numerical accuracy against an independent
reference. The fused HC calculation is closer to FP64 at sampled points, while
small changed inputs cross existing BF16/FP8 rounding boundaries downstream.

Across complete neural forwards with those different inputs, exact learned
expert IDs or attention top-k IDs are quality comparisons, not universal
ownership invariants. Their differences must be measured, including set overlap
and final output distributions; they cannot by themselves establish a wrong
expert or invalid attention key. Each arm must independently satisfy the actual
production ID, visibility, route-coverage and format contracts. The identity
prefix used by the indexer is a specific example where a simplistic causal-ID
assertion would contradict existing masking semantics.

Request identities, cache source/generation, isolation, once-only publication,
lease lifetimes, cancellation and refunds remain strict structural contracts.
A diagnostic may continue after reporting a cross-forward numerical/choice
difference to exercise these contracts, but must preserve the failed quality
checks and must not label the whole run numerically qualified. Actual-model
logits under matched prefixes and expert-content fingerprints provide a separate
bounded quality screen. A few such samples do not prove general language quality
or establish an end-to-end throughput improvement.

## Earlier warm-expert architecture audit

No new architecture is supported strongly enough to recommend a build from this audit. The warm trace strengthens the recurring weight-delivery/decode/publication diagnosis, but does not identify a currently available fast IQ2 or grouped-BF16 implementation that the engine accidentally excluded through bitwise validation. Repeating cached vendor GU or generic CK screens would ignore existing qualified negatives.

This is an independent source/evidence review only. No build, GPU execution, model policy or activation precision was changed.

## Bitwise diagnostics are not the performance contract

At unchanged BF16 operands and F32 accumulators, a different K reduction order can change F32 results and the subsequent BF16 rounding. Vendor GEMMs normally permit that. Suitable acceptance is independent numerical checks plus actual model-quality evaluation with the same adaptive expert policy and activation boundaries, rather than reproducing every token bit for bit. Exact codec reconstruction, row mapping, ownership, masks and routing are different requirements: numerical tolerance must not conceal a wrong expert, incorrect scale or missing contribution.

The completed vendor work already made this distinction:

- [Compact vendor F32-output GU](../evidence/vendor-f32-gu/README.md) permits changed K order and fully finite non-bitwise outputs. BF16 hidden NMSE is2.2e-9–6.8e-9, with319–2943 differing words across Q256/512/1024. It preserves decoded BF16 weights, BF16 input, F32 gate/up through the original clamp/SwiGLU and the final BF16 hidden edge. Nevertheless, all-cost vendor execution loses3.47×/1.82×/1.49×. At Q1024 even expansion/gather-excluded Lt pair plus activation loses to compact execution including gather. It was rejected by speed, not by exact equality.
- [Native-hot Lt](../evidence/native-hot-vendor-control/README.md) allows reordered BF16 gate/up outputs, preserves native FP8-restored BF16 input/hidden boundaries and passes numerical gates. It demonstrates no material complete-path win at Q2048/4096/8192. Its accepted differences are not a reason to repeat it unchanged.
- The [raw actual-operand WMMA diagnostic](../evidence/raw-wmma-actual-repeatability/README.md) retains the failed strict CPU recurrence check instead of calling it model correctness. Its register-only rate is informative about issue capability; it is not a deployable exact engine or a reason to waive actual output checks elsewhere.

Future arithmetic experiments should explicitly state which F32 reassociations are allowed before writing their oracle. A split-K or tree-reduction implementation would need full F32/BF16 output errors, independent FP64 spots and a paired model-quality screen; bitwise mismatch alone would not reject a numerically sound variant. That permission does not make a slower measured architecture fast.

## What the later trace actually adds

The [later-call full/bypass ATT](../evidence/iq2-weight-reuse-warm-att/README.md) finds a6019-tick median K64 frontier in canonical full execution versus1470 with weight reuse, close to the first-call6051.5/1420 comparison. Typical pacing therefore survives roughly250ms of fixture work; it is not confined to the first cold invocation. Successful WMMA pooled median is17 raw ticks in full, bypass and raw issue controls, with much larger gaps between canonical stages.

Those ratios are not removable wall fractions. The bypass changes weight/address behavior; it does not isolate a standalone codec service time. Different wave populations, one sampled SIMD and uncalibrated tick frequency remain. Neither all resident waves waiting at one frontier nor low SMU memory traffic establishes a free independent hardware pipeline.

The canonical source already shares decoded weights across128 query columns, reuses B fragments and alternates gate/up across independent accumulators. A persistent CTA cannot retain a whole128-channel G/U BF16 K panel:2,621,440 bytes exceeds workgroup LDS, before activations. A K-major traversal across multiple N tiles instead introduces F32 partial-accumulator storage; the [existing persistent-loop budget](compact-gu-post-calibration-decision.md) prices20.7MB of added read/write traffic per tile across79 boundaries. F32 reassociation could relax the sum order, but does not remove these live accumulators or their storage.

The closed B-only direct-to-LDS proposal also cannot be rescued by weaker numerical equality: gfx1151 lacks that hardware load path. The four16-head attention split loses the intended residency before numerical concerns arise. These are architectural/resource constraints, not oracle artifacts.

## Existing library/representation coverage and the missing proof

The available vendor control expands IQ2 weights to their canonical BF16 values, gathers input and calls ordinary GEMMs. It does not execute the compact IQ2 representation directly. An API labelled grouped MoE does not by itself imply an IQ2 codebook loader, DS41 mixed-format edges or a better schedule on gfx1151. Prior small-query grouped-FFN improvements address a different decode regime; they cannot be scaled into large8192-row prefill.

A panel/grouped BF16 library engine could theoretically amortize dispatch and tile packing across experts. That path has not been empirically exhausted, but it has no demonstrated gain after the matched full-channel vendor pair already loses with expansion excluded. A new experiment would need an identifiable mechanism that removes substantial delivery/publication overhead without substituting comparable gathers, expanded global traffic or F32 intermediates. Merely combining gate/up into one larger matrix does not remove the output and nonlinear-edge costs; the current compact implementation already fuses gate/up and SwiGLU.

Re-encoding IQ2 into a different approximate hardware format is a different weight-policy experiment. It cannot be called unchanged adaptive precision simply because activation buffers remain BF16. Likewise moving routing weights across SwiGLU, BF16 rounding or native FP8 restoration changes the model edge, rather than just reassociating an F32 sum. None is authorized by this audit.

## System budget and decision

Current573.333→1000tokens/s requires about1.744× throughput, or42.67% less time for identical work. The older traced component ledger is a different measurement scope:408.805s routed FFN,253.155s dense GEMMs,118.981s attention,43.271s indexer and230.308s other/outside work in1054.520s. It must not be rescaled and presented as measured untraced timing. Even in that favorable additive illustration, doubling routed FFN and dense together is insufficient to reach1000; concentrating on a few-percent codec/launch or allocator improvement cannot close the whole gap.

The actionable result is therefore **none yet**, rather than inventing a new grouped-kernel campaign. Numerical freedom should be available to a concrete future design, and validation must distinguish benign reassociation from faulty mapping/codec arithmetic. The current evidence does not show an existing high-performance kernel rejected for that freedom, nor a new prepare-plus-FFN architecture with a credible system-sized gain. Retain the warm trace as the source of the delivery/publication question and require a new, quantified mechanism before another implementation.
