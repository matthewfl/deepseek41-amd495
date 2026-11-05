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


## Single-build static qualification

Parent build37477 completed0; no second build or GPU execution by this agent. Generated-source hash matches plan. The candidate is247 logical VGPR versus253 for the same-binary original, both55,296B LDS, private0, compiler spills0, WGP mode1, wave32. Actual disassembly contains zero scratch instructions in both. This does not claim an occupancy increase.

Both bodies contain16 static WMMA and32 `ds_load_b128` instructions; the helper's arithmetic/K-loop/epilogue source was retained. Candidate has32 `v_perm_b32` instructions with register/immediate byte tables, no `flat_load*`, no grid `global_load_b64`, and no sign `global_load_d16_u8`. Original has16 grid b64 and16 sign d16_u8 instructions plus16 compressed flat_b64 and16 flat_d16 scale loads. Candidate payload and precomputed F32 scales use global_b32, including explicit scale offset128. It has128 signed-int-to-F32 conversions and96 signed bitfield extracts versus original144 byte-to-F32 conversions and16 half-to-F32 conversions. These are complete-function STATIC counts across initialization/loop/epilogue, not dynamic instruction counts or percentages of runtime.

BF16 rounding still uses the original `q4x_f2bf` integer-add/bitshift expression. Canonical decoding/full output proofs remain outstanding until parent-authorized GDB execution. Static receipts at `~/.cache/ds41-runs/actual-iq2-nibble-source/{kernels.hsaco,resources.txt,resource-summary.json,isa.txt,baseline.s,nibble.s,isa-summary.json}`. No performance result follows from this gate.

## CPU arithmetic proof and first execution

`bench/check_iq2_nibble_arithmetic.py` checks every63,488 finite F16 encoding ×16 subscales ×3 magnitudes ×2 signs:6,094,848 cases, including192 signed-zero cases. Both F32 product bits and final BF16 bits match. NaN/Inf F16 scales are excluded; this mathematical identity does not qualify GPU lowering or packed layout. Exact result is `cpu-arithmetic.json`.


## First execution failure and host-oracle repair

Parent's first GDB run passed the independent permute and synthetic grid/sign/subscale BF16 checks, printed6,183,199,844B steady owners, then stopped at the first actual expert's inverse scale check BEFORE timing. Canonical CPU-to-GPU BF16 row comparison had already passed. The failure was a host oracle type bug: under HIP, `ggml_half` is `half`, so `ggml_fp16_to_fp32(b[kb].d)` numerically converted the value into a uint16_t rather than reading its bits. The repair copies `d` into uint16_t with memcpy and records complete scale diagnostics on any future mismatch. No device arithmetic or tolerance changed.

First failure binary/object/codeobject/log/source/include/plan are retained in the artifact's `first-failure/`. Authorized single repair compile/link22474 completed0 under exclusive flock; no GPU execution by this agent. All4,970,352 bytes of device `.text` are identical before/after (SHA256 `7e7c84bbc56b8699dd0cbb8427cf23690dab63f2fc6fc1308d385ef58698e916`). Thus the prior resource/ISA gate remains applicable; full actual-weight/output qualification and performance remain outstanding at this receipt.
