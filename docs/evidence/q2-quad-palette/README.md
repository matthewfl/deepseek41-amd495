# Exact four-lane Q2 palette: compile-first dependency control

The current Q2 down trace contains six complete working waves. Per wave it
executes 1,152 WMMA, 1,152 F32 FMA and 1,152 software BF16 rounding add3
instructions, plus 13.3385 other vector instruction entries per WMMA. This is
[the current generic production wrapper](../current-q2-big-production-att/README.md),
not the old scratch-bearing helper. Prior scale-word prefetch removed particular
waits without a substantial timing win; this experiment does not repeat it.

Q2 has four affine reconstructed values for each 16-weight scale group. Four
contiguous decoder lanes share that row and group but currently each reconstruct
four values. A fixed candidate has each lane compute one code value with the
same F32 affine expression and BF16 rounding, exchanges the four BF16 results
within that quad, and uses packed byte permutation to select its own four
weights. Both scale groups handled by a lane remain distinct. This reduces
rounding/FMA constructions from eight to two per lane/K64 row packet, without
approximating values, changing quantization or moving model precision boundaries.

This differs from IQ2 cooperative three-magnitude work: Q2's four code values map
directly to four lanes, require no magnitude/sign grid loads and use no persistent
K256 table. It still pays cross-lane delivery and packed selection; lower round
counts alone do not prove lower complete cost. Geometry, tile/route policy,
prefetch loads, K16 order, output stores and LDS layout remain unchanged.

The generator `bench/prepare_q2_quad_palette.py --output NEW [--compile]` creates
a private translation unit. No production source is modified or GPU work run.
The CPU proof covers all 36 K64 positions and row/quad scale identities, and all
16 pairs of two-bit values for byte selection. It does not prove floating-point
lowering; that requires unchanged affine association and the existing independent
full CPU-decoded BF16/FP64 GPU oracle.

Predeclared gates are recorded in the artifact plan: no spills/private bytes,
unchanged 36,864-byte shared allocation and no increase over the baseline's
encoded register allocation. Require at least 20% fewer non-matrix vector
entries in the repeated decoder and at least 25% fewer rounding constructions;
new cross-lane instructions must also be counted explicitly before deciding
whether to execute. Then the original q128/q341 full F32/CPU-BF16/FP64,
guard/immutable checks must pass before sustained ABBA timing. Require at least
1.25x complete down-projection gain at both sizes, positive in both round
directions, before considering mixed FFN. Close a failed fixed candidate without
geometry, precision, scale-prefetch or alternate-palette sweeps.

Compact down accounts for about 99.63 seconds in the 1,043.48-second current
traced run. Even a hypothetical 2x there alone saves only 49.82 seconds; this is
one component of the required coupled improvements, not a route to 1000 TPS by
itself. No server throughput claim follows from its instruction budget.

## Completed compiler and small-runtime result

The private translation unit compiles in 47.68 seconds. Baseline/current
function instruction text matches the qualified c382 function after local-label
normalization (4,271 entries). Candidate logical VGPRs rise 169→173, while both
kernel descriptors retain the same encoded 224-word field. Both have 36,864
bytes LDS, zero private/spills and the same 32 static WMMA sequence. Descriptor
allocation is not measured physical residency.

In the four repeated decoder row blocks, RNE/FMA constructions fall **32→8**,
other vector entries **360→253**. The candidate adds **24 LDS lane-exchange
instructions**, making 277 versus 360 entries when these are counted alongside
vector entries. That passes the fixed compile gate, but the different pipe and
dependency costs are not equivalent cycles. The complete function contains other
paths; its 192→144 static RNE count must not be mislabeled as the repeated
packet reduction. See [compile-gate.json](compile-gate.json).

Both q128 and q341 numerical-only processes pass in under one second each,
followed by both sustained timed processes in about 15 seconds each. Independent
full CPU canonical Q2/BF16 references, 64 FP64 spots, all finite/poison/output
checks, exact full F32 comparisons, all nine allocation guard pairs and original
source/pointer/descriptor snapshots pass before and after timing. All four GDB
inferiors exit normally and actual runtime library mappings match pinned files.
The module-only fixture loads no model and uses 16 CPU BLAS threads.

|Complete Q2 down, ms/call|Current|Quad palette|Current / candidate|
|---|---:|---:|---:|
|q128|1.5185|1.5286|0.99339x|
|q341|3.9922|4.1110|0.97109x|

q128 round ratios are 0.96721/1.02049; q341 ratios are 0.97300/0.96919. The >=1.25x
both-size gate fails. There is no material measured improvement. The added lane
exchanges and their completion dependencies are real emitted work; the timings
do not isolate their individual cost or prove they explain the entire result.
Removing three quarters of affine rounding constructions did not translate into
a faster complete down operator. No new capture is needed to reject integration.

**Close this fixed palette without a variant, mixed FFN or full-model run.**
The prior scale-word result remains distinct: this was an actual arithmetic
reuse mechanism rather than another attempt at removing those same waits.
Production and the **569.632-TPS** four-stream baseline remain unchanged.

Reproduce host preparation using `bench/prepare_q2_quad_palette_host.py
DEVICE_ARTIFACT --output NEW_HOST`, then `python3 NEW_HOST/run.py`. The generated
runner derives from the retained Q2 oracle/ABBA runner, pins its inputs, takes
the shared GPU flock and refuses to overwrite run logs. Each process has a
120-second timeout. New guard pairs add 4,608 bytes; the candidate has no extra
inference owner or new expert representation. The arithmetic reuse has full
runtime numerical evidence on these finite synthetic inputs, not an exhaustive
proof over every possible half-precision bit pattern or model-quality claim.

## Paired instruction trace: arithmetic removed, exchange dependencies added

A subsequent **diagnostic** SDK7.14 capture selects the first matching baseline
and candidate q128 numerical dispatches, IDs 36 and 37. The host retains its
original independent CPU/FP64 and before/after guard/snapshot checks. GDB exits
normally; both exact code-object identities and native runtime maps pass. The two
raw traces are 4.21 and 2.77 MB within separate 64-MiB limits, with no incomplete,
dropped or overflow warning. All observed waves close at the correct function
entry/end: baseline 32 working plus four sentinels, candidate 30 plus four.
No wave is excluded. These are different sampled populations on CU1/SIMD0,
not global coverage or a matched latency benchmark.

|Executed entries per working wave|Current|Quad palette|
|---|---:|---:|
|WMMA|1,152|1,152|
|Other vector, including RNE|15,366|11,538|
|RNE add3 subset|1,152|288|
|LDS lane exchange|0|864|
|Other LDS|2,064|2,064|
|Wait instructions|1,875|2,451|
|Scalar/control|7,758|7,758|
|Vector memory|846|846|
|Barriers|89|89|

The actual dynamic reduction matches the intended mechanism, but 3,828 fewer
vector entries are accompanied by 864 lane exchanges and 576 extra waits. Net
instruction entries fall only 2,388 out of 29,163 (8.19%); different instruction
pipes/latencies mean even this is not a time prediction. The four-lane exchanges
lowered to `ds_bpermute_b32`, not ordinary register moves.

SDK links identify 14,040 candidate wait instances whose listed outstanding
producers are exclusively those lane exchanges. Their preissue-field median is
two raw ticks and maximum 17,703, so treating every added wait as uniformly
expensive would also be incorrect. The total 154,844 raw units overlaps among
waves and is not elapsed GPU time. The combined LDS/exchange and VMEM-linked
waits remain distinct; this trace does not establish DDR saturation or exclusively
attribute the failed timing to the lane exchanges.

The parser specifically verifies that wait-link keys index **code.json**, not
the dynamic instruction array. It matches occurrence order only when per-PC
link and event counts agree. One static wait PC per arm has 35 links versus 36
executions per working wave; all its occurrences remain in the full instruction
census but are excluded from linked-producer stall classification. No inferred
producer latency is assigned to that ambiguity. See
[att-analysis.json](att-analysis.json) and
`bench/analyze_q2_quad_palette_att.py ARTIFACT`.

This profile closes the arithmetic-only explanation: the measured kernel did
remove the repeated affine rounds, but retained the matrix, memory, staging and
control work and introduced another delivery dependency. It supplies no
qualified new large-gain variant. The prior uninstrumented failed timing gate
remains authoritative; instrumented durations and wave medians do not replace it.
