# Cooperative IQ2 magnitude production: measured negative

Latest result: the unchanged final implementation passed full numerical checks
but was slower in both complete-GU controls: 2.277→2.406 ms at q128 and
5.921→6.327 ms at q341. No production integration follows. The sections below
retain the source hypothesis, compiler diagnosis and pre-timing decision history.
See [timing evidence](../evidence/iq2-cooperative-magnitudes/README.md).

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
work uses only columns 0–63. The first early-formation compile introduced
spills and is rejected without GPU execution. The single directed correction
prefetches raw group headers/scales before current matrix work, then forms
and writes magnitudes after that work and before the existing post-matrix
barrier. It replaces the old per-lane scale caches rather than retaining both.
That barrier publishes the padding before next-stage tile decode. The earlier post-store barrier ensures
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

## Resource feedback and final structural correction

The initial early-formation control compiled with 256 VGPR and 28 bytes of
private storage; moving formation after WMMA but adding producer raw caches
still produced 256 VGPR and 36 private bytes. Both fail before GPU execution.
Neither result is a timing or numerical rejection of cooperative decoding.

The final source correction removes the extra producer loads and persistent
payload entirely. Write `tid=8a+2r+b`, with `a` in 0..31, `r` in 0..3, and
`b` in 0..1. Assign row `a+32r`, group `b`. This is a bijection over the
128 rows and their two groups. The existing per-thread four-row packet and
scale arrays already hold exactly this producer value in slot `r`. Explicit
four-way register selection after WMMA reuses those arrays; there is no new
header load, pointer calculation or persistent producer cache. This costs
register selections but distributes actual magnitude work across all lanes.
It retains the original scale caches.

This structural correction first passes a compile/ISA gate; passing resources
alone is insufficient, because complete-loop instruction counts must also
improve. Additional compilation is limited to mechanical repairs justified
by the emitted code, with no geometry or parameter sweep.

The register-reuse version exposed an unintended consequence of the candidate’s C++ expressions: conditional
expressions over array-element lvalues selected addresses, then loaded through
the chosen pointer. The IR contains pointer PHIs and the ISA contains dynamic
scratch accesses. Explicitly selecting scalar prvalues is a mechanical repair
to test before interpreting this as unavoidable register pressure. It applies
to both half-scale elements and integer packet fields; integer type alone does
not make an array-element expression a prvalue. No GPU run is justified by a
source operation count while that storage defect remains.

## Final compile result: not qualified

The scalar-prvalue repairs were optimized back into indexed raw-packet arrays.
Those versions retained 48 private bytes and 63,488 LDS bytes, and some had
byte-identical machine code. Thus frontend pointer PHIs were not a sufficient
explanation or fix. Optimized IR retained the two raw-packet arrays; the
additional 8,192 LDS bytes match one 32-byte per-thread array across 256 threads.

A full-word register-permute selector removed the optimized IR allocas and
restored LDS to the original 55,296 bytes. It still required 256 VGPR, 28
private bytes and six reported VGPR spills, with eight actual scratch
instructions. This is genuine remaining register pressure rather than the
previous indexed-array lowering. The current baseline is 253 VGPR with zero
private storage and zero spills. The candidate fails the resource gate.

RNE constructions fall from 24 to six, and static VALU count in the complete
loop CFG falls from 323 to 237. Static CFG counts do not weight the four
K16 iterations and conditional paths into dynamic issued work, and are not
a measured speedup. No numerical or timing GPU experiment was run, no
production code changed, and no throughput gain is claimed. The source and
compiler evidence are retained so a future architecture can reuse the finding
without repeating this sequence.

## Pre-timing correction to the resource decision

Inspection of the final kernel’s actual CFG shows that the spill stores occur
before the K64 loop; only two b64 and one b32 scratch reloads occur within it.
LDS is unchanged, and the reported 253-versus-256 VGPR counts alone do not
prove a residency reduction. The earlier zero-private cutoff is our screening
heuristic, not a user requirement or a measured performance failure. Rejecting
the implementation without any timing would overstate the evidence.

Before seeing timing results, permit one bounded run of the unchanged final
fixture with its existing independent numerical/immutability checks and
sustained alternating q128/q341 windows. All numeric thresholds and the
predeclared 1.20x complete-GU gate in both cases remain unchanged. Charge
all scratch, pad publication, selection, activation and output work. No
variant, retry, model load or production change is included. This measures
the tradeoff instead of assuming that three reloads negate saved arithmetic.
