# Cooperative unique-group IQ2 magnitudes: complete GU control is negative

**Qualified complete-GU timing is negative.** Unchanged v6 passes all numerical
checks, but q128 is0.94615x and q341 is0.93580x versus current baseline. Both
paired rounds lose in both cases, failing the predeclared1.20x follow-up gate.
The final register-selection repair removes unintended addressable arrays;
actual register allocation remains256VGPR/28B private/six spills versus
baseline253/private0/spills0, with55296B LDS in both. The initial compile rejection
below is retained as history; its zero-private heuristic was explicitly waived
**before timing** rather than treated as a proven runtime failure. No production
source, dispatch or configuration changed. This rejects this implementation in
these fixtures, not every cooperative decoder or a hardware capability.

## Exact source mechanism and safety audit

Current selector BIG GU has BM128/BN128/BK64/256threads and pitch72 BF16 words.
Each thread prefetches four rows, two matrices, one32-weight group per row.
Four lanes redundantly construct the same three BF16 magnitudes for each group:
24 source RNE constructions/thread/K64. Unlike masked lane sharing, the proposed
producer assigns one distinct group to **every** lane, producing six magnitudes
(three gate, three up) per lane and512 unique matrix/groups per CTA/stage.

The final mapping is `iRole=(tid>>1)&3`, `row=tid/8+32*iRole`, `ib=tid&1`.
For `tid=8*a+2*r+b` this is exactly `(row=a+32*r,ib=b)`, a bijection over128x2.
It selects an already-prefetched `iq2_g/u[iRole].y` and its existing cached base
half. No extra producer global/header loads, payload cache or scale cache are
introduced. All original K256 half-scale refreshes remain. The CPU group/epoch
proof checks163840 consumer packets over80 K64 stages/two matrices.

Each selected magnitude pair is an aligned `uint2{lo,hi}` in Ag/Au row padding:
half slots64..67 for ib0 and68..71 for ib1. `lo` packs BF16(8*d),BF16(25*d);
`hi` is zero-extended BF16(43*d), so its upper16 bits remain zero. The original
FP32 association/software BF16 RNE and selector/sign/permute operations stay
unchanged. Four-lane consumers load that same packed magnitude. Explicit byte
oracle checks16384 three-permute selections, independently of GPU execution.
No new arithmetic approximation or expanded weight owner is proposed.

All WMMA readers address0..63. Ordinary packet stores cover exactly0..63;
the producer padding writers are unique and disjoint. The two4-half slots are
8-byte aligned at pitch72; tight3-half packing was deliberately avoided.
Bootstrap is rawload→magnitude publication→**one added barrier**→decode→existing
barrier. Steady state is original next rawload→current WMMA→select/publish next
magnitudes→existing post-MMA barrier→decode next→existing publication barrier.
Current consumers have finished their padding reads before the next iteration
can overwrite padding. BN128 epilogue staging uses Bs after the loop, with no
concurrent magnitude reader. Source-added padding traffic is4096B writes and
16384B reads/CTA/K64; these are source/issued widths, not physical DDR.

The retained helper patch and generator are private. The original baseline
helper/wrapper remains in the fixture, including pointer/format/sentinel guards;
only a cloned selector-true helper is changed. An existing BF16-expanded reference
is retained solely as the qualified independent operand/output oracle.

## Bounded compile history and actual compiler mechanism

All six small direct-fixture compile/link processes exited0. Each change after
the initial proposal followed an explicit parent instruction; none executed on
GPU. Original handles and complete pins are in `compile-summary.json`.

|Artifact|Reason|VGPR|Private B|VGPR spill metadata|LDS B|
|---|---|---:|---:|---:|---:|
|Baseline|Current selector helper|253|0|0|55296|
|v1|Initially requested separate unique producer, early formation|256|28|6|55296|
|v2|Directed after-MMA formation with separate raw producer words|256|36|8|55296|
|v3|Directed reuse of original four cached slots, ternary selection|249|48|0|63488|
|v4|Directed half-bit prvalue repair|249|48|0|63488|
|v5|Directed header-prvalue repair as well|249|48|0|63488|
|v6|Directed three register permutes/header, fixing materialization|256|28|6|55296|

v3 frontend IR has half-class address `phi ptr` followed by memcpy. However,
frontend repair alone is not evidence of successful register lowering:
v3 and v5 **entire device `.text` is identical**, SHA256
`af28cab7cf8799a9589b43849781052804137129c9ee9079630e801ce79aeacd`.

CPU `opt -passes=default<O3>` on retained v5 bitcode leaves only two allocas of
`[4 x uint2]`; half arrays have scalarized. It folds four-way header value
selection back to a dynamic GEP choosing byte offsets4/12/20/28. Actual machine
code has the corresponding dynamic scratch load and LDS load, plus26 scratch
encodings overall. The extra8192B LDS matches32B/thread for256threads. Do not
attribute all48 private bytes to half arrays or interpret zero spill metadata as
zero private storage. Generic O3 is an analysis pipeline, not a claim to reproduce
the exact AMDGPU backend pass sequence; actual ISA/resources establish the defect.

v6 consumes each header through three `amdgcn_perm` full-word selections;
selectors0x03020100/0x07060504 select second/first operands respectively. Generic
O3 now has **zero allocas**. Actual LDS returns55296B, confirming the materialized
array problem is fixed. Nevertheless actual scratch remains: stores at offsets
0/8/16/20 and corresponding fixed-offset loads; six VGPR spill metadata entries
corroborate genuine register allocation pressure. This was the initial compile
gate failure; the pre-timing exception and actual comparison below supersede
that stopping decision without erasing the resource evidence.

## Whole-K64 instruction accounting and materiality limit

The analyzer counts the entire strongly connected CFG component containing all
16 static WMMA encodings: raw prefetch, producer, consumer, address/control,
refresh/invalid/tail paths and scratch are included. It also weights the inner
K16 loop four times. This is a **static all-path inventory**, not a dynamic
full-valid-path count; mutually exclusive paths are not asserted to execute
together, and VOPD is one encoding. It does not turn into an issue-time fraction.

|Final v6 versus current baseline|Baseline|Candidate|
|---|---:|---:|
|K64 CFG static RNE add3 encodings|24|6|
|K64 CFG static VALU encodings|323|237|
|Four-K16 weighted static VALU encodings|377|291|
|Four-K16 weighted static total encodings|1057|1018|
|Four-K16 weighted static LDS encodings|76|86|
|Four-K16 weighted static waitcnt encodings|121|127|
|Actual scratch encodings in whole kernel|0|8|

The genuine24→6 RNE reduction is offset by register selection, padding delivery,
address/control and scratch. It is not a235-post-MMA-only decoder comparison.
At the original compile gate, no net dynamic-issued reduction or credible1.20x
whole-GU gain had been established. The subsequently authorized unchanged-v6
test below measures complete cost and fails that gain gate; static counts do
not explain away its negative result. No physical traffic, complete-FFN or
serving-TPS claim follows.

The prepared host fixture retains the qualified nonperiodic eight-expert q128/
q341 inputs,20 distinct K256 base halves/row, CPU-decoded BF16 full-word oracle,
FP64 spots, F32/BF16 hidden full comparisons, poisoning and immutable checks.
Its endpoint for any future timing would be the maintained clamped SwiGLU BF16
hidden output, with original warmup/alternating windows. Those checks now pass
for unchanged v6 in both cases. Frozen HIP DSO is the current
`02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c`;
library/source/binary pins and terminal states are retained per artifact.

## Pre-timing exception and unchanged actual test

Parent decision `69a50e8b` precedes execution:256 versus253VGPR occupies the same
rounded allocation class, and identical LDS gives no demonstrated residency loss.
The four stores before the loop, three reload encodings within K64 (two b64,
one b32) and final reload must be charged to complete operation instead of assumed
fatal. The fixed candidate, numerical thresholds and1.20x-both-cases gate remain
unchanged. `timing-plan.json` was written before execution and records that
exception; original compile-gate failures are not rewritten as passes.

Original execution34578 is terminal0; GDB inferiors1004606/q128 and1004653/q341
exit normally. One shared nonblocking GPU flock covered both cases, released at
terminal. Each GDB process had timeout120s/kill-after5s and return-child-result;
the second case ran only after the first passed all checks. This was normal user
execution, no sudo/MSR/root process. The runner's historical `root-ack` flag means
the coordinating agent's acknowledgment, not a request for user/root permission.

The actual fixture was unchanged SHA256
`233ddbe0352ee27454b2236317e95e4bdaf3ebcdb1f2bd37dc9bf7531e91a108`.
CPU `ldd -r` succeeded; GDB `start`/`info sharedlibrary` before continuing shows
the pinned current HIP/base dependencies at the private artifact paths. All
source, binary, device-object and DSO pins agree before/after both cases.
Current baseline and candidate are embedded direct fixture kernels; this does
not claim the private candidate was installed in the production DSO.

Both cases compare every F32 result and BF16 hidden word with current baseline
and the independently CPU-decoded BF16 operand reference. CPU decoding checks
188743680 weight words/case;32 independent FP64 output spots pass at NMSE
2.4114e-10/q128 and2.1531e-10/q341 against unchanged1e-9 maximum. BF16 hidden
2359296/q128 and6285312/q341 words pass full bit equality, nonzero/finite and NaN
poison checks before/after timing. All seven inputs retain exact bytes/FNV hashes.
No tolerance, input, kernel, ordering or clamp changed after qualification.

## Sustained whole-GU result

The timed endpoint is maintained clamped SwiGLU **BF16 hidden output**: lookup,
cooperative magnitude formation/publication, all LDS/scratch delivery, matrix
work and activation/epilogue are included. Each arm warms for at least3s, then
two ABBA rounds provide eight windows, each at least1s. All windows remain in
the receipt; no retry, alternate kernel or extra tuning followed.

|Case|Baseline median ms|v6 median ms|Speedup|Paired round speedups|
|---|---:|---:|---:|---|
|q128|2.276711|2.406298|0.946147x|0.952391x /0.945153x|
|q341|5.921109|6.327355|0.935795x|0.940450x /0.925359x|

Candidate latency rises5.69%/6.86%. Every candidate window is slower than every
baseline window within its case. This supports a negative result for unchanged
v6; it does not isolate losses from scratch, extra LDS, selection instructions,
scheduling or clocks. Read-only50ms raw firmware telemetry is retained with
hashes. Its1s filter crosses window boundaries and cannot supply clock-normalized
or causal utilization claims. This synthetic eight-expert GU fixture is neither
complete mixed FFN nor actual serving TPS.

`timing-analysis.json`, `timing-result.json`, the predeclared plan and both raw GDB
logs preserve the result. Full raw stdout timestamps/telemetry remain in the pinned
artifact directory. Reproduce analysis only with existing
`bench/analyze_iq2_selector_codebook_gu.py` against that artifact; a new execution
requires a fresh output location and the same shared exclusion protocol.
