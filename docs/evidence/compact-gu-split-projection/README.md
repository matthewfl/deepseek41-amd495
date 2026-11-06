# Sequential canonical compact gate/up: resources improve, complete GU loses

The genuine lower-register single-projection control passed all numerical
gates but lost when timing **gate+up together**, including raw F32 gate
materialization. No production integration or further variant follows.

|Routes/expert|Fused mean ms|Sequential G+U mean ms|Fused/split|
|---|---:|---:|---:|
|128|2.814509|3.069543|0.9169x|
|341|7.626702|7.981178|0.9556x|

These are arithmetic means of two window means per arm in one ABBA sequence.
Each window lasts at least300ms, with substantial baseline drift retained.
At q128 both split windows are slower than both fused windows. The split
latency increases are9.06%/4.65%; neither size demonstrates a net improvement.
Original run handle60608 returned0; GDB inferiors555759/555793 exited normally
under one exclusive shared-flock scope. No source/binary changed after timing.

## Source coverage and exact controlled difference

The [private generator](../../../bench/prepare_compact_gu_split_projection.py)
adapts the actual fused IQ2 helper, retaining current W32 BM128/BN128/
WTM32/WTN64/NT256 mapping, raw packet and F16-scale prefetch, original decoder
arithmetic/BF16 operands, ascending K16 order and current short-A schedule.
It removes the second projection's consumers; emitted ISA confirms compiler
elimination of unused second-weight delivery/decode/accumulator work. Each
projection has8 static WMMA encodings instead of fused16.

GATE stores **raw unclamped F32 dot products**, with Dh=null and F32 stores
required on every gate launch. UP reads that F32 plane and applies the same
canonical DS4 clamp/SwiGLU, then rounds only the final hidden output to BF16.
There is no BF16 gate intermediate. Candidate arm execution launches GATE then
UP on the same stream inside each event window. The standalone fixture owns
one F32 gate plane,9,437,184B at q128 or25,141,248B at q341. Every valid
route/channel is overwritten by GATE before UP reads it; no clear or separate
initialization pass is required or omitted.

This is distinct from the negative [single-projection ring](../iq2-single-projection-ring/README.md):
that control uses512threads,8producer+8consumer waves, two weight banks,
consumer-B handoff/polling and a separate postkernel. The present control has
no producers, ring/protocol or postkernel. Generic`mmb_tile_gemm` supports IQ2
prefetch but uses a different fully unrolled fragment schedule; it was not
silently substituted for current canonical short-A. Prior vendor and native
split controls are relevant negatives, but do not test this exact canonical
compact consumer. This was one compile-first control, not a tile sweep.

## Actual resource gate and charged costs

|Kernel|Logical VGPR|SGPR|LDS bytes|Private/spills|
|---|---:|---:|---:|---:|
|Canonical fused|253|—|55,296|0|
|GATE|163|45|36,864|0|
|UP+SwiGLU|164|46|36,864|0|

Both projections retain wave32/WGP mode and production launch-bound minimum1;
no min3 occupancy clamp forced spills or hid cost. Logical163/164 round to168
under the considered24-register granule. Three CTA LDS allocations total110,592B
and six168-register wave allocations total1008words per lane, below the
respective128KiB/1536 necessary budgets. This establishes a plausible six-wave
resource class, not measured six-wave residency or utilization. Runtime fixture
attributes print UP164VGPR/36,864B/private0; the compile gate separately records
GATE163VGPR and both actual code objects.

Higher wave context count is not free extra matrix concurrency: fused four
waves with16 accumulator vectors each versus split six with8 each gives fewer
aggregate accumulator chains, despite more schedulable contexts. Extra costs
remain substantial and are included:

- BF16 activation delivery occurs twice. For a complete128-row tile,K5120,
  the extra logical B read is1,310,720B; caches may serve it.
- Fragment loads rise from16 LDS128 loads per16 fused WMMA to24 per16 WMMA
  across both projections, because B fragments are loaded again. Stage CTA
  barriers and projection dispatches also double.
- F32 gate writes plus UP reads add8bytes per routed hidden channel. At the
  hypothetical full49,152-route/H2304 operator, one gate plane is452,984,832B
  (432MiB), with905,969,664B additional logical write/read traffic. These are
  source requests, not measured DDR bytes or an admitted production allocation.

A production scratch alias is mathematically available: `ggml-ds41-bulk.h:38`
allocates routed output rows×D×4, and H2304<D5120. Its prefix could hold the
rows×H F32 gate plane using strideH. `mmb-ds41-bulk.cuh:204–229` executes all
compact/native GU and native-hidden work before the first down kernel writes
routed. Every gate reader must finish before any down write; captures/concurrency
must preserve that destructive-alias ordering. No alias implementation, owner
admission or serving change was made. The standalone control deliberately
charges its own explicit temporary.

## Validation and decision

The existing q128/q341 fixture checks188,743,680 CPU-decoded BF16 words per run,
full F32 and BF16 hidden output equality against canonical GU and expanded-BF16
GEMM,32 FP64 spots (NMSE3.13e-10/2.52e-10), finite/nonzero signal and exact
weight/activation/routing-input immutability before and after timing. All pass.
F32 comparisons cover9,437,184/25,141,248B; BF16 comparisons cover
4,718,592/12,570,624B. Eight synthetic random IQ2 experts and selected varying
activation rows are tested, not a full production mixed roster or whole FFN.

Even deleting the older traced compact-GU population entirely would remove
only its182.924 traced seconds; that is not an untraced914.457-second budget
measurement or a1000TPS forecast. This tested split delivers no such saving.
The natural resource improvement is real, but extra delivery/materialization
and complete-operation costs remain. Close this sequential canonical split
candidate, with no additional trace/variant/integration justified.

[Compile gate](compile-gate.json), [plan](plan.json), [normal run](run-result.json),
[analysis](analysis.json) and both GDB logs preserve hashes and timings. Raw
source, fixture, assembly, device object, executable and frozen DSOs remain at
`~/.cache/ds41-runs/compact-gu-split-projection-v1`. One initial source-only
sanity assertion expected3 textual U-MMA branches; actual source has4. That
assertion was corrected before any compiler invocation. Exactly one private
compile and the two preapproved size runs were performed; no timing-led edits.
