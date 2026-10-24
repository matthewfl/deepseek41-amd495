# Contingent paired confidence width with truncated draft blocks

Source-only preparation; not qualified or enabled by this change. The existing
block override may use fixed q3 or the existing adaptive+confidence pair with
qcap3. Adaptive-only and confidence-only profiles still fall back to checkpoint
block5. All remaining eligibility guards and checkpoint5 admission stay intact.
The production controller's existing minimum width is two; this adds no width1
policy. Terminal output-budget truncation remains existing behavior.

B2 supplies both proposal rows consumed at qcap3: padding adds a dummy first
row, and the head uploads from the next row. Narrowing verification therefore
uses a prefix of the same proposal chain, without shortening the draft graph
or changing target verification, commit, rollback, or retained feature rules.

Pending coordinated validation: build/run `ds41-draft-block-policy` and
`ds41-gpu-paged-dspark-session`, with block selectors2/3/4 and both
`DS41_DRAFT_CONFIDENCE_VALIDATION=1`. The session fixture
retains existing acceptance/rejection, cancellation, capped-step continuation,
rollback and journal comparisons. Its retirement-log check additionally
requires confidence-controller activation and a positive actual forward count
for the requested effective block. Repeat fixed-mode controls. No GPU or build
was performed for this leaf while the normal qualification was active.

Integrated native build, CPU guard test and actual paired B2 GPU session now
pass; see [the integrated block validation](effective-mtp-block.md). No normal
paired-controller full-model qualification has completed yet.
