# Cooperative IQ2 magnitude production: bounded hypothesis

The calibrated UMC fixtures put compact GU at about 16–17 GB/s while the
matched streaming read control reaches 239–241 GB/s. Existing instruction
traces expose packet/lookup completion and K64 publication gaps. This does
not prove a removable timing fraction, but it makes repeated decoder work
a more relevant target than aggregate DDR prefetch.

## Actual redundant work and proposed ownership

The current selector GU maps eight threads to each 64-weight row slice.
Each parity selects one 32-weight group; four lane pairs select different
eight-value packets of that same group. All four recompute the same three
BF16-rounded magnitudes, derived from the block half scale and group scale.
With four rows per thread and gate/up together, this names 24 magnitude
conversions per thread per K64 stage.

The candidate maps each of 256 threads to row `tid/2` and group `tid%2`.
Each computes the gate and up magnitude triples once for that unique group: six
conversions per thread. This redistributes unique work across all lanes. It is
**not** a masked leader-lane calculation, which would retain the same SIMD
instruction issue cost while adding shuffles.

Each Ag/Au row has pitch 72 BF16 values, of which current matrix readers use
only columns 0–63. Store each triple as an aligned four-half slot in columns
64–67 or 68–71. Readers load the packed low/high magnitudes, then retain the
existing selector, sign, register-permute and BF16 tile stores. Encoded model
weights, activation precision, F32 accumulation and final BF16 rounding do not
change. No permanent expanded weight bank is created.

## Synchronization and costs

Next-stage magnitudes can be written to the padding while current-stage matrix
work uses only columns 0–63. The existing post-matrix barrier publishes the
padding before next-stage tile decode. The earlier post-store barrier ensures
previous-stage padding readers have finished before the next producer writes.
Bootstrap needs one additional barrier; no K-loop barrier or LDS allocation is
added. This ownership proof applies only to the qualified selector BIG helper.
It must not be generalized to other geometries without checking their readers.

Costs include extra group-header/scale reads, padding writes/reads, and an
additional dependency before matrix work if the compiler waits for magnitude
production early. Reduced arithmetic does not guarantee reduced latency. The
prior global BF16-table control is a negative for expanded global-table
materialization, not this cooperative on-chip publication; its failure is
nevertheless strong reason to demand a decisive gate.

## Gate before any GPU experiment

Build one isolated candidate against the qualified current GU helper/fixture.
Inspect emitted ISA and resource metadata: count actual magnitude conversion,
selector, load/store, wait and matrix instructions; require a material net
reduction in issued decoder work, unchanged WMMA order/count, no private
storage or scratch, no additional LDS, and no worse allocation class than the
current 253-VGPR implementation. Report any earlier VMEM/LDS dependency rather
than assuming publication overlaps useful matrix work. Stop if the resource or
instruction gate fails; do not sweep geometries or relax it.

Only after that gate, a bounded q128/q341 complete-GU comparison may be useful.
It must reuse existing independent full-output/decoded-weight/FP64/immutability
checks and sustained alternating windows, with a predeclared 1.20x gain in both
cases to justify full routed-FFN follow-up. No isolated win establishes serving
TPS. Even doubling all expert GU would save only about 10.5% of the current
instrumented wall, so this is one potential contribution, not a complete
1000-TPS architecture or a claimed speedup.
