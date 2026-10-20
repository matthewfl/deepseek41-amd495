# Structural IQ2/Q2 pipeline review, source only

The existing MMB codec adapter exposes a larger opportunity than more tile or
sign-expansion knobs. It computes a64-value K slice by calling full256-value
codec decoders and filtering their output stores with `mmb_quant_slice`.
No new GEMM is needed to remove this redundant codec invocation work.

For IQ2_XXS, dequantize_iq2_xxs tid maps to `il=tid/8`, `ib=tid%8`, and emits
positions `32*ib+8*il+[0..7]`. The old adapter invokes all32 tids per64-value
stage; only8 contribute. With eight lanes per weight row and k0 divisible64,
`ib=(k0%256)/32+(lane&1)`, `il=lane>>1`, `tid=8*il+ib` covers exactly the wanted
64values with one existing decoder call per lane, versus four calls before.
The source bytes, codebook/sign rules and final BF16 cast remain unchanged.

For Q2_K, decoder tid maps to `n=tid/32,l=tid%32` and emits four positions
`128*n+l+[0,32,64,96]`. Only n=(k0%256)/128 contributes to the current64slice.
Selecting tids `32*n+lane .. 32*n+lane+24` by8 halves decoder calls; the unchanged
slice filter still picks the proper lower/upper64values within that128half.
There are no dependencies on discarded output stores: existing decoders issue
independent scalar stores with no cross-tid reduction or synchronization.

The engine owner's guarded exact-slice patch was source-reviewed before the GPU
gate. Its caller guarantees k0 steps64 and lane0..7; row/K tail handling remains
in the original caller. Tests must cover all four k0%256 positions and nonzero
block offsets, actual BF16 result bits, canaries and representative zero/tiny/
negative/large scales. Source inspection does not establish a4× speedup: compiler
DCE or conditional sinking may already remove some unused arithmetic.

Another pipeline gap is separate. `mmb_tile_gemm::load_regs` prefetches raw A
weights for its specialized IQ4/Q8/BF16/Q5_1 cases, but generic WTYPE>=32 merely
sets weight_ks and prefetches B. Generic IQ2/Q2 A global reads and decode happen
inside `store_lds`, after the previous MMA/barrier, without the same raw A
prefetch overlap. The native `mix-wmma-moe.cu` explicitly preloads the next packed
raw block before its matrix work. Inspect actual waits/resources after the cheap
exact-slice gate before considering a larger loader refactor.

IQ2 MMQ is not wholly scalar and does not redo its codebook lookup per output
cell. `load_tiles_iq2_xxs` expands signed integer codebook values into shared
memory once per tile, reused across token columns. Its main arithmetic distinction
is in `vec_dot_q8_0_q8_1_mma`: fresh integer accumulators every32K values are
converted and multiplied by per-block dA*dB into FP32 output sums. Native MIX
WMMA and existing MMB instead dequantize16-bit operands in LDS and retain FP32
matrix accumulators across K, avoiding per32-output rescaling. The failed exact
sign-permutation tweak changed only one unpack operation and left that cost.

Existing MMB is therefore an appropriate reuse target if its codec and pipeline
can be made efficient. It already contains routing, tile construction, tail
fragment skipping and WMMA math. Its BF16 activation/weight rounding differs
from legacy MMQ's Q8_1 activations; preserve explicit arithmetic/quality notes
and CPU references rather than claiming bitwise equivalence between engines.
