# Canonical compact GU with compact wave64 accumulators

This is a private, single-geometry discriminator, not a production change.
BM128/BN128/WTM32/WTN64 remains fixed. Eight wave32 groups of256threads become
eight wave64 groups of512threads. The hypothesis concerns cooperative delivery
and scheduling under measured VMEM starvation; **both layouts still provide
four independent logical WMMA waves per SIMD with two resident workgroups**.
Wave32-equivalent lane occupancy doubles; independent WMMA chains do not.

## Exact layout and source changes

[AMD's WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) describes both wave
widths and the compiler builtins. The [official matrix calculator](https://github.com/ROCm/amd_matrix_instruction_calculator)
accepts gfx1151: BF16 A/B each occupy8VGPR/lane for both widths, while F32 C/D
occupy8words in wave32 and4 in wave64. Inputs repeat over four16-lane quarters
in wave64. Its coordinate rules give the following private transformation:

- `lane=tid&63`, `wave=tid>>6`, with unchanged `wm=wave%4`, `wn=wave/4`.
- G/U each have2×4 matrix fragments: accumulator storage128→64words/lane;
  short-A input storage stays48words, not24. All K16 reductions keep their
  original ascending order and BF16-input/F32-accumulator operations.
- Input row remains `lane&15`; each16-element fragment is duplicated four ways.
- Cooperative IQ2 rows4→2 and activation packets4→2 per thread, using512 rather
  than256 in every private cooperative stride. Total canonical payload stays
  the same. More lanes do not eliminate the decoder's total work.
- C tile ownership is `token=4*e+(lane>>4)`, `m=lane&15`, e0..3. The old
  `2*e+lane/16` rule would overlap output ownership in wave64.
- Each wave still stages256F32 values in1KiB LDS. All64 lanes then gather one
  float4: `token=lane>>2`, `segment=lane&3`, M offset `4*segment`. BF16 hidden
  stores pack four values into uint2. Every512threads reaches both CTA barriers;
  invalid destination/tail guards enclose stores, never those barriers.
- Ag/Au/Bs remain three128×72×2B allocations:55,296B total. Scratch selection
  counts eight waves via NT/64, not NT/32. No extra LDS owner or repacked weights.

The same matrix tiles require the same number of WMMA calls:512 per CTA/K64,
40,960 per CTA at K5120, each performing8192FLOPs. Wave64 is not a larger matrix
instruction. Logical fragment LDS reads per CTA double due to extra replication,
and ordinary wave64 VALU instructions execute both32-lane halves. Those costs
can offset any cooperative staging benefit.

## Resource proof and observed compilation

[AMD's ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf)
uses24-register wave32 versus12-register wave64 allocation granules on devices
with1536 normalized wave32 registers/SIMD. Count a wave64 register as **two**
normalized words, rather than comparing156 directly with253.

The private object `~/.cache/ds41-runs/compact-gu-wave64-v1/gfx1151.hsaco`
compiles with156logical/allocated VGPR,55SGPR, wave64/WGP mode1,
55,296B LDS, zero private/spills and no scratch instructions. Its SHA256 is
`e75222437040d167219b0dbdb273d5b71ab58c6113b7aac8ee554220181c2831`.
Root's minimal builtin capability receipt is separately retained at
`~/.cache/ds41-runs/wave64-builtin-capability-v1`; capability alone was not a
mapping or performance test.

Two workgroups need4wave64/SIMD:4×2×156=1248≤1536. Their LDS requirement is
110,592≤131,072B/WGP. Sixteen total wave64 groups/WGP are32wave32-equivalent
slots, eight/SIMD, below the retained16-slot ceiling. A512-thread workgroup is
within the device limit. Thus the necessary two-workgroup resource gate passes.
This is not measured occupancy. Original253words×256threads=64,768 physical
words/WG; candidate156×512=79,872: total physical register storage **increases**.

The kernel requested launch_bounds(512,2). Actual zero private/spills matters:
there is no evidence that the requested minimum was reached by spilling. Do not
add a register clamp or change geometry to rescue a failed resource gate.

No prior compact GU wave64 test was located. The older Qwen dense Q8 wave64
experiment in `llm-lab/records/amd495-q8-wave64-summary.json` corrected an output
row-stride bug and gave essentially equal timing; it is neither this codec nor
this accumulator redistribution. The earlier format-lanes audit only rejected
halving all operands, which this design explicitly does not assume.

Root authorized one bounded correctness/ABBA test after this gate. It must use
identical canonical nonrepeated IQ2 payloads and varying BF16 activations, retain
full CPU-decoded-weight checks, complete F32 and BF16-hidden equality, independent
FP64 spots, finite/nonzero/immutability checks, and include the GU epilogue. No
model or serving-throughput claim follows from this isolated test. A negative
result ends this discriminator without a wave-width/geometry sweep.

## Completed discriminator

The [qualified result](../evidence/compact-gu-wave64/README.md) passed full
canonical decoded-weight, F32/BF16 output and FP64 spot checks. q128 gives only
1.00562×; q341 gives0.97872× with substantial baseline variation. Resource
feasibility did not produce a material performance gain. This candidate is
closed without another geometry/wave-width sweep or production promotion.
