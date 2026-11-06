# A bounded F32 HC normalization/projection control

The corrected end-of-128K PREP profile shows about6.4ms for the attention HC
prelude and7ms for the FFN HC prelude per2048-row packet. The older full-model
trace attributes34.888s to the true-F32 HC coefficient GEMMs. Normalization and
other HC work have separate budgets; the latest88s aggregate HC-pre wall is not
all removable coefficient work.

The current path materializes normalized F32 residuals before multiplying a
F32[20480,24] matrix. There is no affine normalization weight. A distinct
control therefore computes24 dot products and the sum of residual squares in
one partitioned traversal, then reduces the partials and applies the RMS
factor. The existing Sinkhorn/split and collapse using the **previous** pre
coefficients remain separate and unchanged. No cross-layer memo or delayed
canonical-state publication is required.

This keeps F32 weights, activation storage and arithmetic, but it changes
reduction order and the placement of F32 rounding. It is not bit-exact. The
historical audit's prohibition on factoring the scale describes its then-strict
policy, not an empirical negative under the current reassociation allowance.
Numerical qualification must cover actual checkpoint HC weights, full mix and
downstream HC outputs, independent FP64 spots, finite/extreme-scale inputs and
immutable operands. A successful component still needs complete PREP/state
qualification before serving integration.

At2048 rows, normalized residual storage is167.772MB. Avoiding its write and
subsequent reads does not establish an equal DDR saving. Eight K partitions
need1.6384MB of F32 partials for24 dots plus one square sum per token. A naive
per-token formulation requests about4.027GB of coefficient data logically;
cache and token reuse must be examined rather than assumed. The complete
measurement must charge partial production, reduction, synchronization and
scratch ownership, not just the main dot kernel.

The next experiment is one private implementation and one geometry, followed
by resource inspection and bounded complete-operation numerical/timing gates.
The stage target is roughly2x for normalization plus coefficient projection;
this is a test threshold, not a forecast. No tile sweep or production default
change is justified beforehand. Even a positive result addresses only part of
the approximately396s saving still required for1000 aggregate TPS.

Existing controls must not be repeated under a new name: the F16-weight fused
HC kernel does not cover these F32 weights; the true-F32 Lt replacement had
only a small overlapping complete-operation gain; and post/collapse/RMS fusion
already has a retained integration failure. See the HC pipeline and integration
evidence for those separate results.
