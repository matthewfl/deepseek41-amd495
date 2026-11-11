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
