# Actual compact GU instruction audit

Offline source/ISA only; no GPU, build or new benchmark. Retained artifacts `~/.cache/ds41-runs/actual-sorted-ffn/{isa.txt,kernels.hsaco}`; exact code-object/ISA SHA256 and PC-window opcode counts in counts.json. Reproduce with bench/count_actual_gu_isa.py. PC windows are intentionally tied to this binary; assertions reject an unmatched count rather than silently infer another kernel.

Scope actual big compact GU128/128/WTM32/WTN64/IQ2, full valid128-query descriptor, D5120. Source mmb.cu load_regs/store_lds/paired-short-A loops. Per wave/K64 steady stage:

|Work|Instruction/source count|
|---|---:|
|Native BF16WMMA|64(16static×4K16)|
|Operand ds_load_b128|64|
|Staging ds_store_b128|12(8Ag/Au+4B)|
|IQ2 packet/scale loads|16(8b64+8d16)|
|Activation vector loads|4b128|
|Lookup loads|16(8grid b64+8sign u8)|
|Decode VALU encodings|704|
|Prefetch VALU encodings|64|
|K16 matrix-window VALU encodings|18×4(including64WMMA)|

The steady full-path subtotal840VALU encodings/K64 corresponds to13.125/knownWMMA, close to but not identical with prior whole-kernel counter13.59. Initialization/epilogue, address/control outside windows, inactive tails and counter classification prevent treating that agreement as a full dynamic counter reconstruction. VOPD encodings count as one here even when containing two arithmetic operations. Source totals over80K64slices give5120WMMA/full wave; no unqualified full-tile multiplication across the actual ragged roster.

Decode PC51AAD4..51C148 contains64sign cndmask,64v_add3_u32(0x7fff BF16 rounding),64low-bit ANDs,32packing lshl_or,64grid-byte→F32 plus8aux-byte conversions and8F16→F32 scale conversions. There are58single-mul encodings plus11dual-mul encodings. The all-valid weight-row path executes all four row groups; row-guard routing blocks skipped on that path contain scalar control, not additional VALU. These counts show substantial codec/address/rounding work beyond waiting for tables, without attributing its elapsed cost.

That decode window also contains105s_delay_alu annotations and11wait sites; prefetch contains two vmcnt0/lgkmcnt0 drains while packing half scales before current WMMA. These are hazard/wait **sites**, not observed stall cycles or wall fractions. Remaining payload/input accesses may overlap. Source has two CTA barriers perK64 plus initial barrier (161over80stages); barrier latency is not implied by the count.

For a wave with wn=0/1 in a partial128 descriptor with valid rows n, let j=clamp(ceil((n−64wn)/16),0,4). WMMA issue is16j/K64. Current short-A source still loads gate/up fragments independent of active B groups: operand b128 count32+8j/K64. Full-capacity weight decode/table/staging cost remains even when some query fragments are inactive. The actual per-expert16-fragment arithmetic receipt is authoritative; descriptor capacity is not issued dot work. Small-kernel geometry is a different consumer and is excluded from this big-GU table.

A lossless4-bit consumer is informative only if its machine body removes the8grid+8sign lookup loads and much of the grid-byte/sign/address work without replacing it with similarly large VALU/permutation sequences, extra spills or changed precision. Scale application and exact BF16 rounding may remain. Keep accumulator geometry/K order and independently validate decoded BF16 values; neither fewer table waits nor fewer encoded bytes alone guarantees speedup.

Raw steady varying-fragment~38TF/s is a different instruction-issue control. Four runtime operand pairs rotate, but the same four repeat over all K groups/blocks; each static unrolled WMMA sees its fixed pair again. This establishes neither a universal GEMM ceiling nor performance/power for fresh real K5120 tile operands. No additional entropy test follows from this audit.

Root's CPU llvm-mc probe `v_cvt_pk_bf16_f32 v0,v1,v2` targeting gfx1151 reports unsupported. This is compiler/target instruction availability evidence only, not a hardware-peak measurement or proof that no other conversion lowering exists. No GPU execution was used for that observation.
