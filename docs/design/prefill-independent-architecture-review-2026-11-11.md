# Independent architecture review and next decision

Three fresh-context, read-only agents independently reviewed the current source
and retained profiles. Their tasks covered whole-engine dataflow, dense
preparation and routed FFN. No build, GPU work or code edit was delegated.
This review does not prove hardware optimality; it records that no new
evidence-backed target-sized exact architecture emerged from those reviews.
The1000TPS objective remains unchanged and unachieved; the last verified
untraced four128K throughput is569.632TPS.

## Findings that affect the next action

Gate/up already shares activation staging. Q_A and its normalization are not
duplicated for the indexer. Matrix composition across output-A/B would remove
an existing BF16 rounding boundary. Persistent decoded-weight reuse, expanded
BF16 weights and split projection schedules have actual prior controls and
cannot honestly be presented as untested ideas.

Four-member dense batching is structurally possible because the stager prepares
members serially, but neither its ownership cost nor a substantial whole-chain
gain is established. Existing Q_B and output-B controls constrain the main
plain-GEMM assumptions. Conversion/copy edge attribution remains imperfect,
but deleting every conversion is already insufficient for the goal. That gap
does not justify an unpriced graph/owner rewrite.

One reviewer proposed updating the old weight-path counterfactual to the current
cached-selector kernel. The FFN reviewer confirmed its required controls:
repeat exact K64 weights, vary activation tiles, bypass only later weight
load/decode/LDS publication, preserve barriers and matrix work, and compare
the instrumented full arm against untouched production. It would measure
combined weight-path opportunity, not pure codec cost or an inference candidate.
The old30.31% result predates the cached selector and is not a current bound.

However, current compact BIG GU occupies117.274 traced seconds,11.24% of wall.
SMALL GU/down together occupy59.599seconds,5.71%. Neither an updated BIG
diagnostic nor another SMALL tuning campaign supplies a target-sized strategy
by itself. No such job is queued merely to manufacture another small result.
The [new warmed counter capture](../evidence/current-gu-wait-counters/README.md)
also does not identify instruction fetching as a large opportunity.

## Precision decision before the integer route

The cached Gufo MMQ route quantizes activations to Q8_1. Our
[exact-encoding census](../evidence/exact-int8-activation-budget/README.md)
shows why its single integer product cannot simply be credited to unchanged
compact BF16 activations: that explicit exact encoding needs2.36planes on
average, plus K-block scale handling. Neither the encoding counts nor Gufo's
short-prompt headline proves a1000TPS implementation.

An optional approximate integer-prefill experiment would be a different scope
from the user's current-activation-precision preference. A clarification has
been sent asking whether to investigate it separately. No answer is assumed;
the production default and existing BF16 path remain unchanged. Expert pruning,
reduced expert count and power-mode changes are not part of that question.

If that scope is selected, the first discriminator should use an existing
integer-MMQ implementation on the same captured compact expert payloads and
BF16-derived inputs, charging activation quantization, gather, both projections,
canonical hidden storage, down and combine. Verify actual emitted integer
matrix instructions before attributing performance to integer hardware. Report
both complete-component time and approximation error, then evaluate paired
actual-model output distributions/heldout likelihood before any serving
integration. Kernel-only timing or unchanged greedy answers on a handful of
positions is insufficient. Preserve the exact BF16 reference throughout.

If current activation precision remains required, this review does not supply
a replacement architectural experiment. Continued exact-engine research needs
a genuinely new mechanism or stronger causal evidence; another default GEMM,
packet-layout or tile sweep is not the proposed next action. The review is
an honest limitation of the current evidence, not a claim that the requested
goal has been achieved or mathematically ruled out.
