# Native FP4 scale folding: CPU/source gate

No device build, GPU run, geometry or precision change. Search of retained native decoder, packet, raw-prefetch and bits controls found no completed equivalent. The [old bits control](../native-e2m1-bits/README.md) explicitly retains F32 multiply and software BF16 rounding; it does not close this operation.

Current source: `runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu:134` (`mmb_decode_native_fp4_packet`) and :150 (guarded direct packet loader). Both use levels `{0,.5,1,1.5,2,3,4,6}`, signed F32 multiplication by the E8M0 scale and `q4x_f2bf`. Its exact unsigned RNE formula is in `qwen4exp-common.cuh:37`. Main and this worktree have the same packet helper expression.

For exponent e in [2,252], magnitude m=code&7:

- m=0: magnitude bits 0.
- m=1: BF16 exponent e-1, fraction 0.
- m>=2: BF16 exponent e+(m>>1)-1, fraction `(m&1)<<6`.
- OR `(code&8)<<12` for the sign, including negative zero.

All nonzero results are normal finite BF16: minimum exponent 1, maximum 254. The represented values are exact F32 products and exactly representable BF16, so no rounding operation is needed. Do not blindly add exponents for m=0. Exponents 0,1,253,254,255 retain the original arithmetic, including its exact software NaN rounding behavior. These cases include subnormals and overflow. This gate does not assume malformed/exotic scales are absent.

Reproduce: `python3 bench/check_native_direct_bf16.py`. It independently multiplies the literal canonical levels by the bit-constructed F32 scale, forces IEEE F32 rounding, applies the literal unsigned q4x RNE formula, and compares all 16×256 outcomes. All 4,016 direct cases and 80 fallback cases pass. The fallback coverage is deliberately canonical, not evidence of a new exceptional-case bit formula. Eight F32 subnormal, 12 infinity, 16 NaN and 255 negative-zero outcomes are counted. Python CPU NaN behavior is not a HIP payload/sign proof: the GPU exceptional path must remain unchanged.

## Instruction budget and next gate

Per eight-value packet, the normal arm can remove eight dependent F32 level selections, eight F32 multiplies and eight software RNE chains (each at least LSB extraction/add-bias/shift in source), plus F32 sign handling. It replaces them with integer magnitude/exponent/sign construction and four pair packs; nibble extraction, raw packet and scale loads, LDS writes, WMMA, activation delivery and barriers remain. A rough scalar source model is about 6–9 integer operations per value plus a packet-level exceptional-range predicate, versus lookup/sign/multiply plus roughly 4–6 rounding/pack operations per value. This is not an ISA saving estimate: packed compiler lowering, range branch uniformity and register allocation can reverse the tradeoff. The reason to inspect a compile is removal of a measured dependent memory lookup plus the actual multiply/RNE population, not just fewer source expressions.

[Current packet ATT](../native-packet-current1024-att/README.md) measured dependent levels-table waits at 0x525c8c/0x52627c (259/276 raw decoder stall units per steady hit) after raw packet/scale waits. Complete-wave other VALU is 12.8684 entries/WMMA. That capture predates raw-prefetch integration; do not treat those waits as current wall fractions. [BIG-only raw prefetch](../native-raw-prefetch/README.md) changed load placement and allocation but preserved this decoder arithmetic. Current instrumented v4 full-run native GU/down sums are 69.391174/41.826064 s; these are not untraced budgets or a 1,000 TPS forecast.

If authorized, change only the normal decoder expression, retaining original exceptional fallback and loader guards. Actual compile must prove level-dependent VMEM removal AND actual multiply/RNE elimination in the normal weight consumer, account added integer instructions/branch, inspect BIG/SMALL GU/down resources and private/scratch, and preserve unchanged fallback. Then numerical all-code/all-exponent GPU decode plus complete native hidden/final oracles are required before any complete-operation A/B. No claimed speedup, no new format, no changed activation edge or permanent owner.
