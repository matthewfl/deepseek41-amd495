# Same-kernel compact GU weight-only attribution

One bounded diagnostic completed normally under root's shared-flock/GDB run
(session51409, inferior549849); no serving code changed. Reusing the first decoded
weight tile measured **2.040700ms versus2.928120ms**, ratio1.43486x and30.31%
lower complete-kernel latency in this fixture. All four alternating ABBA/BAAB
window comparisons agree:28.52–30.75% lower latency. Every reuse sample was
faster than every full sample. This identifies substantial **in-context combined
weight delivery/decode/LDS-publication headroom**, without identifying which
part dominates or supplying a deployable improvement.

## Exact controlled difference

[Generator](../../../bench/prepare_iq2_weight_reuse.py) copies the current
production `mmb_tile_gemm_glu` and real `build/server/compile_commands.json`
flags, including IQ2_PREFETCH, PAIRED_K16_LOOP and PAIRED_SHORT_A. Private source
retains the complete dependency/helper prefix through routed GU, avoiding
unrelated production dispatch instantiations. BM128/BN128/WTM32/WTN64,
K5120, ascending K16 order, DS4 clamp/SwiGLU and F32 output are unchanged.

Both arms call **one compiled `diagnostic_gu(..., bool reuse_weights)` entry**:

- Arm0 loads raw IQ2 packets, decodes and publishes Ag/Au every K64 stage.
- Arm1 performs those weight operations at stage0 only, then reuses Ag/Au.
  Both arms still read actual varying activation rows and write Bs every stage;
  WMMA fragments, accumulators, stage barriers and output order are shared.

Each gate/up IQ2 row repeats its first valid64-weight packet across all80
K64 stages, including the scale and each64-value packet's scale/sign fields.
Activation words remain independently generated across K. This differs from
[old PRELOADED](../iq2-gu-ablation/README.md), which also skipped activation
staging and used separate compiled specializations. It also differs from
address-alias controls, which still decoded every stage. It implements the
[narrower comparison](../iq2-mixed-instruction-roof/feasibility-followup.md)
without introducing a new codec or pretending a register-only mix is faithful.

## Compile/ISA and correctness gates

Both runtime arms have253 logical VGPRs,55,296B LDS, scratch0,256 threads;
production compact IQ2's emitted reference also has253 logical VGPRs. Runtime
HIP attributes report253 registers,55,296B shared, local0 and one active block/CU.
These attributes do not establish actual occupancy or concurrent residency.

The frozen assembly's runtime flag skips raw packet loads directly to four
varying `global_load_b128` activation instructions. Its later runtime branch
skips weight codebook/sign/decode/eight `ds_store_b128` weight publications
directly to four activation `ds_store_b128` instructions. Both arms enter the
same ascending four-K16 inner loop, containing16 static WMMA encodings, with
the two original stage barriers retained. Exact assembly line windows and
opcode counts are in [compile-gate.json](compile-gate.json); these are static
encodings, not cycle fractions. Compile/link exited0 before root authorized GPU
execution. The JSON's `GPU_executed:false` records that earlier gate's scope.

The [normal-exit log](gdb.log) establishes:

- All188,743,680 expanded BF16 gate/up words match independent CPU canonical
  IQ2 row decoding and repeat exactly at K64 offsets.
- Full2,359,296-element outputs match bitwise for runtime arm0 versus original
  IQ2, arm0 versus independently expanded-BF16 GU, arm1 versus arm0 and arm1
  versus expanded-BF16 GU. Every output is finite and nonzero; sumsq114.9722685.
- 41,359,577 activation words differ from their first64-position counterpart.
- All gate/up weights, activations and four routing-metadata buffers retain
  exact bytes after execution; their seven FNV1a64 receipts are logged.

The literal `no_GPU_result_before_run1` in one CHECK line is inherited stale
metadata text, not execution status. The actual resource/output/immutable
receipts and normal inferior exit prove this run executed. No source or binary
was modified after the run to conceal that label.

## Timing scope and limits

[Analysis](analysis.json) preserves all16 samples: eight per arm, each the
median of five HIP-event measurements after a warm call. Four windows alternate
ABBA and BAAB. Arm0 range2.841160–2.960441ms; arm1 range2.005441–2.103320ms.
Each window's ratio uses its two arm sample means; the1.43486x headline uses
the two overall medians. These are one-run observations, not confidence bounds.

Eight synthetic experts with128 routes each give144 CTAs and48.318GF useful
GU work. This is not the real full roster or a whole packed-FFN timing. Power
mode was not changed; per-arm clock/power measurements were not collected.
Runtime branching and compiler scheduling/lifetimes remain confounds even
though static allocation and the kernel entrypoint are identical. This bypass
jointly removes weight loads, lookup, arithmetic and LDS publication; its
latency difference cannot be partitioned into those components, called pure
codec time, converted into a physical issue ceiling or multiplied into the
untraced914.457-second serving budget. Prior negative transformation controls
remain valid. No production candidate, new sweep or1000TPS claim follows.

Immutable raw artifacts, executable, device code object, exact assembly,
source, fixture and frozen DSOs remain under
`~/.cache/ds41-runs/iq2-weight-reuse-runtime-v2`; hashes are in the compile gate.
[Plan](plan.json) retains the actual compile/link commands. Both compilation
and the separately authorized run used the shared GPU lock. The generator
itself never executes a GPU program; its `--compile` action only builds/links.

## Paired ATT: weight dependency removal is real; matrix delivery remains

One separately authorized paired ATT capture of the **same v2 binary** completed
normally (handle81297, child550480, SDK return0,4.522s). Installed qualifiedSDK
`ds41-sdk-attach-7.14`,64MiB ATT/SE0/CU1/SIMD0, anchored `^diagnostic_gu\(` and
iteration list `1 2` selected dispatch8=arm0 and dispatch10=arm1. These are the
first numerical-gate calls, with no earlier matching warmup. Capture event
timings do not replace the unprofiled result above.

Both traces contain16 observed full waves, each5120WMMA. Entry/endpgm,
stitched counts, PC scope `[0x9200,0x12130)`, codeobject identity, CSV/wave
instruction-hit closure and CU/SIMD coordinates all pass. Captured complete
`.text` **and** `.note` equal the frozen v2 device object byte-for-byte. Raw
buffers are5.8/3.0MiB, below64MiB, with no truncation/drop/unknown/error warnings.
Complete observed waves are not whole-device coverage. The trace reports256
allocated VGPRs; static metadata and runtime attributes retain253 logicalVGPRs.
[Analysis](att/analysis.json), [plan](att/plan.json), [normal result](att/result.json)
and [offline analyzer](../../../bench/analyze_iq2_weight_reuse_att.py) are retained.

|Dynamic decoded entries per WMMA|Full arm0|Weight-reuse arm1|
|---|---:|---:|
|Other VALU|12.5578125|1.0009766|
|VMEM loads|0.5648438|0.0710938|
|LDS loads|1.003125|1.003125|
|LDS stores|0.193750|0.0703125|
|Wait instructions|1.7314453|1.5462891|
|Barriers|0.0345703|0.0345703|

Each arm has81,920 observedWMMA and82,176 LDS-load entries. These are decoded
entry counts, including one count per VOPD entry, not cycles or utilization.
Roughly92% of otherVALU disappears while the real activation staging and
matrix-fragment population remain. Raw-packet packing wait `0xb3d4 vmcnt(0)`
and codebook waits `0xbfbc vmcnt(3)`/`0xc4e4 vmcnt(1)` each have1264 hits in
arm0 and zero in arm1, confirming later-stage weight dependencies were bypassed.

The residual current-K16 dependency remains at the exact same PCs. Eight B
128-bit fragment loads precede the current gate/up fragment loads; interspersed
`lgkmcnt(3)` guards are followed by `lgkmcnt(2)`→gateWMMA and
`lgkmcnt(0)`→upWMMA. The loop advances to the next ascending K16 only after
current work. Selected decoder stall observations per hit are:

|Same PC|Full arm0|Weight-reuse arm1|
|---|---:|---:|
|`0xb6e0 lgkmcnt(3)`|40.70|55.54|
|`0xb810 lgkmcnt(2)`|30.66|43.41|
|`0xb814` gateWMMA|0|0|
|`0xb81c lgkmcnt(0)`|17.82|21.45|
|`0xb820` upWMMA|30.62|35.46|

All listed PCs execute5120 times per arm. These wave-local observations can
include scheduling and dependency effects; they cannot be summed into a wall
fraction or attributed uniquely to LDS service, register readiness or matrix
unit occupancy. Larger residual per-hit values do not contradict the lower
unprofiled complete latency: substantial weight work vanished and execution
conditions changed.

This leaves a real matrix/LDS delivery path, but **no new schedule is justified**
by this trace. Existing [j-outer B-fragment reorder](../iq2-gu-ablation/README.md)
was slower, [sustained LDS→register control](../gu-k16-delivery/sustained/README.md)
provided only1.071x, and [full-tile EXEC cleanup](../gu-fulltile-control/README.md)
only1.02156x. Those controls remain closed; a larger unroll/tile/guard sweep does
not follow from remaining wait counts. The positive result here is the
faithful combined-weight-work attribution, not a newly qualified serving
algorithm.

The first authorized ATT attempt failed before initial hipMalloc completed:
`aqlprofile API table load failed`. Its environment omitted the existing
unversioned AQL provider directory. SDK dynamically opens
`libhsa-amd-aqlprofile64.so`; SDKlib supplies only `.so.1`, and the qualified
`prefill-gu-counters/provider` directory supplies the required symlink. Parent
verified that cause and explicitly authorized one fresh-directory retry adding
only that path. The failed process exited134 and was confirmed absent; no trace
was produced. Its [receipt](att/failed-startup/analysis.json), command and log are
preserved. The successful plan records the resolved AQL library path andSHA256.

## Offline timeline: sampled issue gaps, not global hardware idle

### K64 frontiers across the dispatch

An independent [offline census](../../../bench/analyze_gu_stage_frontier_by_k.py)
groups each wave's last-to-first WMMA issue gap at K64 boundaries by K stage.
[Hashed results](timeline/frontier-by-k.json) use successful issue `time+stall`,
16 complete waves per arm and exactly 5120 WMMA per wave.

| K64 stage range | Full median gap, raw ticks | Weight-reuse median gap, raw ticks |
|---|---:|---:|
| 1–9 |6366.0|1397.5|
| 10–39 |6039.0|1412.0|
| 40–79 |6006.5|1432.5|

The larger full-arm frontier gaps persist through the dispatch, rather than
occurring only at its first few K stages. This does **not** establish warmed
repeated-invocation behavior: later K stages access different addresses, and
these are still the fixture's first captured calls. A warm trace remains a
useful discriminator before designing around the longest memory waits. These
per-wave statistics cannot be added into device time or converted to physical
cycles from the available zero-frequency metadata. No GPU run was needed.

The [reproducible offline analyzer](../../../bench/analyze_iq2_weight_reuse_timeline.py)
now constructs a common shader-clock timeline for all observed waves of each
captured WGP1/SIMD0. [Figure](timeline/sampled-timeline.png) shows resident-wave
counts and concurrent LGKM/WMMA preissue stalls, plus exact per-slot states and
successful-issue marks around each arm's longest issue-free interval.
[Timeline receipt](timeline/analysis.json) retains predicates, interval unions,
longest gaps, PC context, occupancy checks and source hashes. No GPU/build was
performed for this analysis.

The API header and JSON writer were recovered offline from cached sparsegit
objects at `rocm-systems` commit`7da43026e4f2ef7600433c38c820732f7a205d22`.
Their format matches the emitted JSON and installed tool symbols; the exact
installed SDK source commit is **not** established. This qualified schema
correspondence supplies these definitions:

- Instruction tuples are `[first_attempt_time,category,stall,duration,code_index]`.
  Successful issue is **time+stall**, not the tuple's first timestamp. For gfx11,
  execution completion is time+duration. Units are shader-clock ticks.
- Wave timeline pairs encode run lengths:0EMPTY,1IDLE,2EXEC,3WAIT,4STALL.
  Each sequence starts at wave.begin and sums exactly to wave.end.
- On gfx11 the field named`cu` denotes a **WGP**, not a hardware CU. Target1 is
  WGP1. Detailed instruction/wave records cover SIMD0 only; other-SIMD files
  contain memory events, not complete arithmetic/control traces.
- Both realtime metadata frequencies are0. Raw shader ticks are preserved;
  no nanosecond/microsecond conversion or Perfetto time scale is invented.

The cached writer sets **both num_insts and num_stitched from instructions_size**.
Their equality is metadata sanity, not independent stitch-completeness evidence.
The current counting script now says this explicitly while retaining separate
entry/endpgm/codeobject/PC/full5120WMMA checks. Historical receipts are unchanged.
For these timelines, all32 recorded target occupancy start/end events exactly
match the16 observed wave lifetimes per arm. All four slots are represented;
there are no unmatched recorded target lifetimes. That crosscheck strengthens
sampled coverage but cannot independently prove hardware emitted no missing
trace events.

A concrete issue-starvation interval appears in full arm0:
**absolute shader ticks2890471–2937391**,46,920ticks, four recorded resident waves
and no decoded successful issue. Slots0/1 next issue at `0xb3d4 vmcnt(0)` after
raw-weight packet loads; slots2/3 next issue at `0xbfbc vmcnt(3)` inside codebook
decode. Their preissue stalls cover the entire interval. The observed event
stream has no packet-loss or thread-trace-stall marker. An other-SIMD VMEM issue
is recorded at2937390, inside that interval: sampled issue starvation plainly
does not establish whole-WGP inactivity. Pending memory work can also continue.

Weight-reuse arm1's longest sampled issue-free gap is3319ticks at642906–646225;
all four waves next issue at epilogue `0xd8f8 s_waitcnt_vscnt`, a store wait.
This comparison locates particular observed gaps; it does not transfer their
lengths into unprofiled production budgets or establish a physical memory cause.

|Union of simultaneous observed conditions, shader ticks|Full arm0|Reuse arm1|
|---|---:|---:|
|All currently resident waves in explicit VMEM preissue wait|341,816|30,872|
|All currently resident waves in explicit LGKM/WMMA preissue stall|39,268|83,583|

These predicates require at least one recorded resident wave, then require
**every currently resident wave** to satisfy the condition. Residency is four
almost everywhere, but may be1–3 at wave transitions; the aggregates do not
silently impose strict-four residency. Intervals are combined on the common
clock, never obtained by adding wave stall durations. The reuse arm exposes
more simultaneous residual LGKM/WMMA stalls while removing most simultaneous
VMEM waits; this is consistent with the earlier same-PC observations, without
identifying a new deployable schedule.

A tick without a decoded successful issue can still contain execution from
previously issued instructions, outstanding memory service, work on other
SIMDs/WGPs, or decoder-unobserved behavior. Consequently neither issue-free
sampled ticks nor the decoder's IDLE/WAIT/STALL labels are GPU utilization or
whole-device idle fractions. The figure deliberately keeps that boundary.
