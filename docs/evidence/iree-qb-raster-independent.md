# Independent paired LLVM23 Q_B ATT review

CPU-only review of the two completed captures; no GPU work, device discovery,
kernel generation or build by this reviewer. Capture source/controller are
committed separately as `6ae1b990`; the positive raster timing is `81b4bed7`.
The original LLVM24 phase decision does **not** supply PCs/resources for this pair.

## Integrity and scope

The reviewed adapter loads exactly one immutable HSACO per process. Its exact
symbol executes once for full numerical qualification,256 direct warm calls,
one diagnostic call and one post-qualification call. Each CSV has259 matches;
the sole decoded dispatch273 equals sorted matching ordinal258. This resolves
the earlier per-kernel-ID/first-capture ambiguity. Both controller/native runtime
identity and immutable codeobject SHA checks pass, with no trace warnings.

Independent ELF-entry/function-PC/module/endpgm/monotonic timestamp and successful
issue checks accept **206 baseline and205 mapped waves**, rejecting zero. Each
has1280 native WMMA and80 barriers. Raw buffers are below64MiB; the complete
observed population is CU/WGP1,SIMD0,SE0, not all-device coverage. Peak recorded
complete-wave overlap is7 in both arms; this is not a CTA count, achieved hardware
occupancy or proof that effective scheduling was identical. Writer count equality
is only a sanity check; the independent entry/end/arithmetic/PC checks are separate.

Both are LLVM23 with244VGPR/18432B LDS/private0. Within-pair machine text differs
only in the two tile-ID scalar shifts. Full numerical checks retain their
original CPU/rocBLAS NMSE and64FP64 thresholds before/after capture. Equality
of every baseline/mapped BF16 output word was separately established by the
original paired numerical qualification; do not confuse it with bit equality
to CPU/rocBLAS, which have small retained rounding differences.

## Result: the gain is at K32 frontiers, not matrix issue acceleration

These are raw ATT ticks in separate warmed processes. No tick-to-time or clock
normalization is supported. Marginal medians cannot be added into a lifetime.

|Per complete wave / successor gap|Baseline median|Mapped median|
|---|---:|---:|
|Lifetime|374475|249742|
|Entry→first WMMA|12103.5|8364|
|First→last WMMA|329863.5|211806|
|Last WMMA→end|33101|29707|
|Within K16 WMMA successor|4|17|
|K16 boundary|235|248|
|K32 boundary|6307|1588|

Within-K16 means are50.64→74.70 ticks, while K32 frontier means fall6645.70→2787.03.
Thus the observed improvement is not faster matrix instruction cadence. Exact
instruction populations remain identical per wave:1280WMMA,320VMEM loads,
1600LDS entries,80barriers,802wait entries,1054otherVALU and292SALU/control entries.
Do not convert median17 into a hardware utilization or roof ratio.

## Fresh LLVM23 producer/readiness mapping

The old LLVM24 `vmcnt(7)`/register attribution is inappropriate. LLVM23 PC0x1b78
`vmcnt(7)` is the **seed** publication. Steady packets issue at0x1c24..0x1c64
into v206..v237 before current-stage32WMMA and two barriers. The first steady
readiness gate is0x1eb8 `vmcnt(4)`, immediately before publishing v218..v221 at
0x1ebc; that packet came from0x1c40. Descriptor extent0x500000 identifies X;
0x5000000 identifies W. The first gate is not automatically a weight-only stall.
Further gates are0x1ec4/1ee0/1eec/1f00. Packet readiness and wait preissue fields
must be measured separately from load issue→wait-attempt lead.

The capture agent's accepted-wave extractor checks all eight packet/load/store
obligations, with39 occurrences/wave and exactly32 intervening WMMA/two barriers
per load→gate. Independently recomputing **all** first-gate X0x1c40 records
reproduces8034 baseline/7995 mapped events exactly: mean load-issue→wait-attempt
lead4561.39→4065.64 ticks, while mean extra wait3145.97→727.04. Thus reduced wait
does not come from more in-wave prefetch lead. The first shared gate cannot
assign its delay uniquely to X or W. The remaining gates' mean stalls likewise
fall34.24/199.83/86.65/85.51→19.55/17.96/15.33/16.26. Do not add the shared gate
four times just because four packet records refer to it. Eighteen independently
retained timestamp examples span first/middle/last waves and stages0/19/38.

The first steady gate's pooled median is2175.5→2 ticks; mean3145.97→727.04,
with mapped p90 still2852.6 and maximum14925. Other steady gates have mapped
median0. This is reduced exposed VMEM readiness with a substantial tail, not a
measurement of cache misses, memory-level service latency or physical DDR.

## Remaining frontier decomposition

For each ordinary transition the analyzer partitions actual successful-issue
times from last current WMMA through first next WMMA. The cuts close exactly
per event. Final-stage transition is kept separate because it has a different
prefinal barrier/fragment schedule. The table gives means over38 ordinary
transitions per accepted wave; medians/quantiles are in the JSON artifact.

|Raw ticks, ordinary K32 transition|Baseline mean|Mapped mean|
|---|---:|---:|
|Last WMMA→first VM wait attempt|337.7|441.7|
|First VM wait preissue|3172.3|714.7|
|First wait success→last LDS store|512.1|200.4|
|Last LDS store→publication barrier issue|388.8|489.8|
|Publication barrier issue→next WMMA|2259.8|913.5|
|Whole frontier|6670.7|2760.1|

These are temporal intervals, not independently removable mechanisms. The last
interval includes rendezvous/scheduling and actual fragment loads/waits; it is
not pure barrier cost. A zero barrier stall field does not remove rendezvous
delay in following instructions. Earlier matrix/memory execution can remain
active while an instruction is delayed. Across waves all such intervals overlap.

Mapped first-gate preissue totals descriptively11.34% of mean sampled wave
lifetime; all K32 frontier gaps43.47%. Neither is a wall-saving ceiling. The
residual is mixed: packet tails, publication/handoff and operand delivery, with
within-stage cadence also slower. This does not establish one remaining global
limiter as either publication or WMMA issue.

## Architectural decision

The raster itself is a demonstrated dataflow/locality improvement: same arithmetic
and packets, different cross-workgroup ordering. The separate unprofiled result
is1.320x versus paired LLVM23 baseline; mapped7.6956ms remains slower than
rocBLAS7.0627ms and is not production-admitted. Those milliseconds must not be
inferred from these raw-tick ratios or extrapolated to sustained server clocks.

A true alternating-LDS-bank pipeline is an untested structural direction, but
**not yet an evidence-supported substantial next kernel**. It would double
18432→36864B LDS and change residency, source lifetime and synchronization. It
could overlap publication with useful math, but first-gate median2 only proves
the packet is ready at the current late gate, not that it was ready at an earlier
proposed publication point. Moving that wait earlier can recreate the stall.
New banks do not delete the fragment work or1280WMMA; losing concurrency could
further worsen within-stage delivery. A budget must identify a legal overlap
schedule, register lifetimes, all barriers and resource consequences before a
single implementation is justified. No barrier deletion/prefetch/tile sweep is
recommended from these numbers.

The measured result therefore supports the locality mechanism and closes the
old hypothesis that a longer arithmetic prefetch lead alone explains the gap.
It does not yet justify a substantial additional mapped-kernel architecture or
production integration. Packet-level lead/actual-wait analysis is owned by the
capture agent and should be read alongside this independent temporal partition.

The compact [phase receipt](iree-qb-raster-independent/phase-summary.json) retains
accepted populations, quantiles, per-PC waits, partition closure and raw/code
hashes. The [packet cross-check](iree-qb-raster-independent/packet-crosscheck.json)
retains sampled timestamps after independently checking all first-gate records.

Reproduce CPU analysis:
`python3 bench/audit_iree_qb_raster_pair.py ~/.cache/ds41-runs/iree-qb-late-raster-v1`.
Outputs are `independent-pair-phases.json` and each arm's
`independent-integrity-phases.json`, retaining accepted filenames, every wave's
phases, all wait sites, integrity pins and all cadence/partition distributions.
