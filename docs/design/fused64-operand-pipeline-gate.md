# Gate for a two-fragment operand pipeline in production fused64

One private **QK-only, two-fragment compile-first discriminator is justified**.
It tests an untested LDS-to-WMMA dependency in the actual integrated consumer.
It is not a forecast of a large speedup. Do not implement a PV variant, change
geometry, or repeat the selected-ID/global-payload prefetch experiment alongside
it. This document records a source/trace audit; no build or GPU run was made.

## What the existing evidence does and does not establish

The [current production trace](../evidence/current-production-fused64-att/README.md)
authenticates the integrated10-argument kernel, logical188VGPR/28SGPR,
57,632B logical LDS, zero private/spills. The SDK reports192 allocated VGPR and
57,856B LDS. Each sampled wave executes640WMMA and120 CTA barriers across40
key tiles. Stall populations are overlapping sampled instruction units, not
removable wall time.

The [ID-hoist control](../evidence/fused64-id-hoist/README.md) genuinely removed
the duplicate selected-ID lookup and premature payload drain, preserved resources
and all output bits, but whole-operation20.228→20.240ms showed no reliable gain.
This argues against assuming that any visible wait is on the device critical
path. It did **not** change current-tile LDS operand scheduling.

The older [PV packet-prefetch experiment](../evidence/attention-pv-prefetch/README.md)
prefetched next global packets in a different two-pass kernel; its5.34% paired
whole-attention result is not a fused64 LDS-fragment result. The
[union prototype resource study](../evidence/ds41-fused-union-resource/README.md)
and its [PV](../evidence/ds41-fused-union-resource/pv-fence/README.md) and
[QK](../evidence/ds41-fused-union-resource/qk-pv-fence/README.md) fences show why
unrestricted operand hoisting is unsafe: all eight PV fragments were live,
and then five QK fragments; scoped fences finally reduced that prototype to195
logical VGPR. Those were different artifacts, not qualification of a bounded
pair pipeline in the current188-VGPR kernel. Preserve the lesson, not the old
prototype's register estimate.

## Actual dependency schedule

Source: `runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn-ds41-fused64.cuh`,
`ds41_prefill_fused64::kernel`. Exact emitted PCs below come from the immutable
`~/.cache/ds41-runs/current-production-fused64-att/ui_output_agent_30490_dispatch_15/code.json`.

| Phase | Current emitted dependency | Independence available |
|---|---|---|
| QK | `493f0/493f8` load K0 into v171:178; `49440` wait; `49448` WMMA into v179:186. Then `49450/49458` load K1 into the **same** v171:178; `49460` wait; `49464` WMMA into the **same** v179:186. This repeats through K7 at `4950c`. | Next K LDS addresses depend on lane/half/constant K16 offset, not on the score accumulator. Q fragments v1:64 are already resident. There is **one dependent accumulator chain**, not eight independent QK matrix chains. |
| PV | `49bd8` WMMA updates v121:128; `49be0/49be8` load next V into v180:187; `49bf0` wait; `49bf4` WMMA updates v113:120. Next pair `49bfc/49c04`, wait `49c0c`, WMMA `49c10` updates v105:112; continues through v65:72. | Eight different output accumulators are independent within this key tile. They share probability v172:179. But there is currently one reused V operand bank v180:187. These are **different output-D fragments**, not successive K16 reductions of one output. |

The QK accumulator dependency cannot be removed without changing the reduction
order. It does not require delaying the *next independent LDS read* until after
the current WMMA has issued. Current reuse of one operand bank plus the per-WMMA
compiler scheduling fence prevents that overlap. A source pipeline must preserve
the fence's bounded lifetime while explicitly separating two operand banks.

## The single proposed transform

Change only the QK `kk` loop. Keep eight WMMAs in their existing ascending
`kk=0..7` order and the same F16 operands/F32 accumulator:

```
A = LDS(K0); wait_until_A_ready
for kk = 0..6:
    B = LDS(K[kk+1])       # different registers; address independent of S
    S = WMMA(A, Q[kk], S)  # identical accumulator chain and operand values
    wait_until_B_ready    # must occur AFTER the current WMMA issue
    swap(A, B)            # compile-time bank renaming, not tensor copying
S = WMMA(A, Q[7], S)
```

An implementable unrolled pair form alternates named `bf16x16 a,b`: load `a0`,
load `b1`, WMMA0, load `a2`, WMMA1, load `b3`, WMMA2, and so on, with compiler
schedule boundaries arranged to prevent unbounded hoisting. A scheduling fence
is not a CTA synchronization and does not itself guarantee latency overlap.
The final machine code is the qualification target. A wait inserted after
issuing B but **before** WMMA(A) would drain B and fail this mechanism even if
the source looks pipelined. Both 128-bit loads making a fragment must use the
other bank; overwriting any current-source word fails the gate.

No reassociated partial scores, extra accumulator, changed sum order, probability
rounding, key order, global fetch placement, selected-ID lifetime, reduction,
barrier, sink, output, or inverse-RoPE change is permitted. The existing next-key
packet fetch remains separate. PV is unchanged in this first discriminator.

## Register and LDS budget

A packed16-half fragment occupies8VGPR words per lane. A bounded second bank
adds **at most one additional nominal8-word live operand**; it adds no LDS and
no persistent packet/score/output buffer. Current persistent Q and O account
for64+64words, current QK score8, and current K8; next global payloads and
control/address/validity state also remain live. Source arithmetic is not a
proof of the allocation peak. Some zero-initialization/address temporaries die
before the QK chain; compiler reuse might keep the total below a new granule,
but this audit does not declare eight arbitrary registers free.

Do not require remaining exactly188logical. With the retained gfx1151 budget
of1536VGPR/SIMD and24-register allocation granules:

| Case | Allocated words/wave | Register-only wave ceiling/SIMD |
|---|---:|---:|
| Current188logical |192|8|
| Candidate≤192logical |192|8|
| Naive188+8=196logical |216|7|

This kernel is wave32/WGP mode with512threads, hence16waves/workgroup. A balanced
placement across four SIMD32 units needs4waves/SIMD for one workgroup and8 for
two. One workgroup needs4×216=864≤1536 words/SIMD; two would need8×216=1728>1536,
whereas current8×192=1536 fits. Two SDK LDS allocations need
2×57,856=115,712≤131,072B/WGP. Thus LDS alone permits two workgroups, and a216
allocation **can remove a theoretically possible second workgroup**. It cannot
be called occupancy-neutral from “only8more logical registers.” Conversely,
these ceilings do not prove actual baseline two-workgroup residency or global
occupancy; the observed sampled-SIMD peak8 is not a whole-device measurement.

Compile/resource receipt must therefore report actual logical and allocated
registers, WGP/wave mode, LDS, private/spills, real scratch instructions and the
emitted overlap. A216 allocation is not an automatic compile failure: it is an
explicit lower residency ceiling requiring parent review before GPU timing.
Do not apply a register clamp or launch-bound change to hide the cost. Do not
start a geometry/register sweep if this one candidate fails to schedule.

## Bounded potential and decision

The completed [profile](../evidence/four128k-prefetch-copies-profile/README.md)
attributes118.981s of1054.520s wall to the entire attention family. Its
`analysis.json` assigns **80.618442579s** to4540 fused64 consumer dispatches.
The proposed QK operand delivery is only a subset of that consumer, excluding
PV, reductions, softmax, global gathering, preprocessing and inverse RoPE.
Even impossible removal of the entire consumer saves at most7.65% of that
run's wall, taking497.182TPS only to about538.34TPS. Hypothetical halving of the
whole consumer saves40.309s, about3.82% wall and gives about516.94TPS. Neither
number is a prediction for this operand schedule, and neither closes1000TPS.
Do not convert the trace's wait units into a percentage of80.618s or118.981s.

**Gate: one private QK-pair compile is justified; GPU timing is conditional.**
First prove two bounded banks, a next-fragment LDS issue before the current
WMMA without an intervening drain, unchanged eight-WMMA accumulator order,
unchanged LDS, no scratch/spills and explicit residency arithmetic above. If
that proof succeeds, parent may authorize one actual current GGML full-operation
ABBA discriminator with all existing bit-exact/FP64/layout/invalid/empty/owned
replay oracles, pack/consumer/inverse costs included. Retain raw per-process
variability; do not promote a tiny or inconclusive gain. A failed mechanism or
no reliable complete-operation gain closes this candidate without another
prefetch variant. No full-model run follows solely from sampled wait counts.
