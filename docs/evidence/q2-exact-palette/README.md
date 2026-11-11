# Exact Q2 palette payload: move repeated reconstruction out of the consumer

Compile-only fixed representation control. No GPU kernels, model, production
code or weight policy have changed. The preceding quad-palette timing failed;
its frozen failed gate is preserved. Its subsequent ATT verified both the
reduced arithmetic and the new 864 lane exchanges/576 waits per working wave.
This control takes a different architectural route: a compact exact palette in
memory, with its conversion cost explicitly charged.

## Representation and ownership

Canonical Q2_K stores 64 code bytes, 16 scale bytes and four half-scale bytes in
an 84-byte block. The private representation stores the **same 64 code bytes**
and 64 BF16 values: four reconstructed values for each of 16 scale groups, in
192 bytes total. This is a 2.286x payload expansion, versus 512 bytes for full
BF16 reconstruction of 256 weights. No approximate code values or new activation
precision are introduced.

A GPU producer evaluates the original affine expression with a runtime code
index 0..3, retaining its F32 association and BF16 rounding. Avoiding compile-time
code0 folding matters for zero/sign behavior; emitted arithmetic and full decoded
word checks remain required. The consumer prefetches the code and two palettes
for its two distinct scale groups, then selects packed BF16 pairs locally.
There is no global expanded BF16 matrix or inter-lane delivery protocol.

For the small eight-expert M5120/K2304 control, canonical weights occupy
30,965,760 bytes. The **additional** palette owner costs 70,778,880 bytes; the
canonical owner remains live. This is not a proposal to expand every layer.
For 336 compact experts across 40 layers the additional payload would approach
118.9 GB, which is not admitted. A future bounded per-layer/cache owner would
need real union accounting, expert-version/source leases, last-GPU-use retirement
and host-pressure adaptation. That work is unjustified before an all-cost win.

## Small discriminator and fixed gates

`bench/prepare_q2_exact_palette.py --output NEW [--compile]` generates a private
source prefix with only the two required Q2 instantiations and a producer. CPU
address checks cover every K64 slice/lane/group/output position. The consumer
retains original tile, route, K16, LDS and F32 output semantics. Compile gates:
no spills/private bytes, original 36,864-byte shared allocation, encoded VGPR
field no greater than 224, no floating reconstruction or shuffle instructions
in the weight consumer, and exact current c382 baseline instruction identity
apart from local-label numbers.

Before any timing, the small host must compare **every palette-derived decoded
BF16 weight** against an independent canonical reference, then preserve the
existing q128/q341 exact full current-F32 output, full CPU/FP64 error, finite/
poison, guard and input/pointer/descriptor immutability checks. This includes
producer bounds and output initialization, not only final-dot checks.

Timing must include canonical84→palette192 conversion, required pointer/metadata
preparation and complete consumer every call. No free warm palette, async work
outside the interval, or duplicate original down operation. Use guarded owners,
GDB, the shared GPU flock, both numerical cases first and original sustained
ABBA methodology. Require >=1.25x **charged complete operation** at both sizes,
positive in both rounds, before a mixed-FFN followup. A library-free cached
consumer timing would answer a different question and cannot pass this gate.

## Compile result and faster iteration

The initial v1 compile rejected CPU-only half-field names in the HIP struct;
no GPU work occurred. Mechanical use of the existing HIP half2 accessors fixes
that in separate v2; the failed artifact is retained.

V2 compiles in **3.62 seconds**, versus about 48 seconds for the full production
translation-unit controls. Restricting instantiations does not alter the baseline:
all 4,271 current function instruction entries match c382 after local-label
normalization. This approach should be reused for isolated operator iteration.

Candidate logical VGPR count is 177 versus current 169, but both actual kernel
descriptors encode the same 224-word field. Both have 36,864-byte LDS and zero
spills/private storage. The consumer contains **zero F32 multiply/FMA, half-to-F32
conversion or LDS lane exchanges**; its remaining 128 static RNE instructions
appear only after the final static WMMA in output conversion branches. Both
retain the same 32 static WMMA sequence. Whole-function non-matrix vector entries
fall 1,680→1,263, total instruction entries 4,271→3,837. These are static
populations, not runtime percentages or a speedup prediction.

[Compile gate](compile-gate.json) and
`bench/analyze_q2_exact_palette_compile.py ARTIFACT` reproduce those checks.
**GPU producer correctness, complete-operation timing and physical admission
remain untested.** Low measured DDR traffic in the preceding warm FFN fixtures
makes extra payload traffic worth discriminating; it does not guarantee cache
latency, delivery bandwidth or whole-server headroom. No TPS number changes.

## Completed all-word qualification and charged timing

The module-only guarded host compiles in under one second. Both numerical-only
GDB processes finish in 1.29/1.19 seconds. GPU-produced palette entries all match
independent F32-FMA/BF16 calculations: **23,592,960 BF16 entries** plus all original
code bytes. Expanding their selected values also matches **all 94,371,840 BF16
weight words** from independent canonical CPU dequantization. This addresses
both unused palette entries and every actual reconstructed weight.

At q128 and q341, full current F32 outputs match bitwise; full CPU BLAS and 64
FP64 spots retain original error thresholds. Poisoned outputs, all eleven
allocation guard pairs and immutable weights, activations, routes, descriptors,
formats, canonical/new pointer tables and palette payloads pass before/after.
Four GDB inferiors exit normally; actual runtime library mappings match pinned
files. Power profile is still balanced. No model is loaded.

Each timed candidate call uploads its 64-byte palette pointer table, rebuilds
the complete 70,778,880-byte palette from canonical weights, then executes the
consumer. These operations are on the same default stream between the same
start/stop events. Baseline runs only its original complete down operation.
There is no palette construction outside the measured call that its consumer
can silently reuse. The initial oracle-only build is not used to omit measured
conversion. The 70.8-MB additional owner and metadata are explicitly retained;
no workspace/admission claim is inferred from this small control.

|Complete charged operation, ms/call|Current Q2|Produce + palette consumer|Current/candidate|
|---|---:|---:|---:|
|q128|1.4529|2.2156|0.65575x|
|q341|3.8575|4.4134|0.87404x|

Both ABBA rounds regress at both sizes, after three-second warmup per arm and
one-second windows. q128 round ratios are 0.65346/0.65807; q341 0.88489/0.86338.
The >=1.25x complete-cost gate fails. The timed processes last about 15 seconds
each, and post-timing full oracles still pass. No full-model or mixed-FFN run is
justified. Removing reconstruction from the consumer is not sufficient when
conversion and the larger exact representation are charged.

**Close this fixed representation without integration or a cache-policy rewrite.**
This does not prove every persistent exact palette cache is slower: that changes
amortization and memory admission. Neither an isolated free-consumer rate nor a
fictitious zero-cost cache may replace this failed measured gate. Existing
canonical experts would coexist with those owners, and a multilayer expansion
is not admitted. No 1000-TPS feasibility conclusion follows from this component.
The qualified four-stream server baseline stays **569.632 TPS**.

Reproduce with `bench/prepare_q2_exact_palette_host.py DEVICE_ARTIFACT --output
NEW_HOST`, then `python3 NEW_HOST/run.py`. The runner pins the generated host,
code objects and libraries, holds the shared GPU flock, refuses log overwrites,
executes both numerical cases before either timed case and caps each process at
120 seconds. Source/model policy and all production kernels remain unchanged.
