# Private lossless hot48 IQ2 nibble control: source checkpoint

Source only: no compile, GPU execution, numerical qualification or timing result. The control is authorized; build and execution await coordinated source review. No production source is changed.

`bench/prepare_iq2_nibble_actual.py` consumes the immutable corrected-Q2 fixture source/plan from `~/.cache/ds41-runs/actual-q2-register-dm-scalar`. It duplicates only the original fused GU helper, retaining BM128/BN128/WTM32/WTN64, ascending-K WMMA order, gathered-row addressing and BF16 hidden output. Original BIG/SMALL GU handle all other experts with disjoint descriptors; there is no BN256 or input-gather owner. Both arms use identical qualified Q2 SSA down kernels and combine. The saved snapshot must contain exactly48 experts with at least256 routes; all source formats must16. This qualifies actual baseline GGUF weights, not authenticated live adaptive versions.

Each 256-weight packet is128B of four-bit signed-level codes plus eight precomputed F32 scales,160B total. Scale bits use exactly `float(F16d)*(0.5f+nibble)*0.25f`. A signed-byte register lookup uses `amdgcn_perm(high=0x00d5e7f8,low=0x002b1908,selectors)`, explicit signed byte conversion and even/odd interleaving. Consumer payload/scales are copied from vector lanes into scalar values before use; there is no component bitcast. Magnitudes/signs/levels are unchanged. The transformed row stride is explicitly `(5120/256)*sizeof(NibbleBlock)=3200B`; fallback retains1320B.

GPU classification builds the384-entry expert remap,48-entry roster and complementary hot/fallback descriptor arrays on EVERY candidate invocation. The GPU pack reads291,962,880B and writes707,788,800B on EVERY invocation, before GU. There is no timed host readback or cached repack. Extra descriptor sentinel CTAs are charged. Original weights remain allocated, and repeated per-BN128 consumer weight reads remain; packing does not remove repeated traffic. New permanent model storage is zero, but the benchmark holds707,788,800B transient storage plus small maps/descriptors throughout both arms. Steady allocation bytes are summed explicitly and checked with the one-expert decode owner against a13GiB diagnostic cap; this is NOT production admission proof. Synthetic representation tests retire before the main owners allocate.

Qualification sequence in the harness:

1. Independent4096-selector byte-permute oracle, including signed levels and zero slots.
2. All256 grids ×128 sign codes ×16 subscales with7 diverse F16 scales, including positive/negative zero, subnormal, negative and maximum finite. Bitwise BF16 comparison uses the original magnitude-then-sign expression, including zero sign bits.
3. Each actual hot expert separately: download its packed blocks, check every code and scale bit against original encoded payload, and compare every GPU-decoded BF16 word with canonical CPU IQ2 decoding. Only one expert's47,185,920B GPU expansion exists at a time; there is no full2.26GB shadow.
4. Full113,246,208-word BF16 hidden and41,943,040-word F32 final output comparisons before any performance result. Hidden equality plus the same down implementation is required, not a tolerance.
5. External compiled resource/ISA review must show absent consumer grid/sign VMEM dependencies and zero private scratch before execution. No such gate has run at this checkpoint.
6. Four alternating paired windows measure GU including classification/packing/fallback, then complete GU/down/combine. Separately measured pack/classification costs are reported without subtracting them from paired totals.

Source generation (light CPU only):

```sh
python bench/prepare_iq2_nibble_actual.py \
  --baseline "$HOME/.cache/ds41-runs/actual-q2-register-dm-scalar" \
  --output "$HOME/.cache/ds41-runs/actual-iq2-nibble-source"
```

`plan.json` records exact baseline/generated/include hashes and inherited compiler/link arguments. Compilation is deliberately absent from the generator. A later coordinated driver must acquire nonblocking `~/.cache/ds41-gpu.lock`, copy the immutable baseline library pair into the private output, execute those argument arrays, inspect resources/ISA, and only then run GDB with the saved actual roster and baseline-layer8 dataset. No production library or full model is involved.
