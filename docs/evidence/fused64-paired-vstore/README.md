# Paired V-transpose stores in the current fused64 consumer

Compile-only one-change attention control. A new
[upstream attention change](https://github.com/Luce-Org/lucebox/commit/245801f0a226bfca08641bb568c38234b85a1344)
provides the lead; the implementation here uses our existing MIT-licensed DPP
helper and current F16 kernel, without upstream quantization or partition changes.

The current authenticated fused64 trace executes 640 V halfword stores per
working wave over 40 tiles, plus 40 validity stores. Each thread fetches adjacent
dimensions for one key, then scalar-writes the transposed plane. Adjacent lanes
own adjacent keys and the same dimension pair. Exchange their packed source bits
with DPP; even lanes write one packed key pair for the even dimension and odd
lanes one for the odd dimension. This changes no floating-point operation,
selection, source fetch, visibility, output layout, owner or LDS layout.

The CPU proof reconstructs all 8,192 halfwords of a complete V tile with unique
writers, correct byte selectors and aligned 32-bit destinations. The same
mapping covers odd/invalid final keys by copying the existing zero payload;
GPU mask/output/guard checks remain required. There is no new global buffer.

`bench/prepare_fused64_paired_vstore.py --output NEW --compile` builds the isolated
header in **0.82 seconds**. Both baseline/candidate have 57,632-byte LDS, zero
private/spills, 28 SGPRs and the same 16 static WMMA instructions. Logical VGPRs
are 188→189 while both descriptors retain the same encoded 192-word allocation.
Candidate emits eight DPP exchanges and no LDS shuffle instructions. The compiler
combines its V writes into four `ds_store_2addr_b32` instructions, replacing 16
scalar halfword writes in the repeated body; the one validity halfword write
and four wide K/score stores remain. Whole-function static entries rise
1,071→1,079: this is a staging/service hypothesis, not fewer total instructions.
No achieved occupancy or bandwidth gain is inferred from metadata.

**GPU numerical and timing tests have not run.** The actual ELF code object is
`candidate-hip-amdgcn-amd-amdhsa-gfx1151.out`; `kernel.hsaco` is the driver's
packaged bundle and must not be confused with the raw ELF during identity checks.
[Resource gate](resource-gate.json) pins the actual ELF and source.

Before timing, retain the qualified current consumer as the baseline and check
full F32 outputs bitwise for complete, partial, empty and invalid selections,
raw128/zero histories and both Q layouts, with unchanged FP64 tolerances and
input/output guards. Run model-free under GDB/shared GPU flock. Require >=1.20x
complete matched consumer or whole-attention gain, positive in both ABBA rounds,
before integration. No geometry/padding/precision/partition sweep is proposed.
Final whole-operator and four-stream checks would still be necessary afterward.
The current traced consumer share is about 81.09/1043.48 seconds; even a
hypothetical 2x there saves only about 40.54 seconds, not the whole target gap.
