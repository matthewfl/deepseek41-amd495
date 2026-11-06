**Later decision amendment, before new compiler or GPU results:** The source
budget below is a straightforward estimate, not a compiler result or lower
bound. One fixed private implementation and bounded small-fixture qualification
are now authorized to resolve actual performance. There will be no model load
or variant sweep. Numerical correctness, ownership and resource checks remain
required; the performance gate is at least 1.20x complete native-heavy FFN at two
representative rosters, with both paired rounds agreeing. Mixed-roster full costs
must also be reported. The historical source-only decision remains below.

# Packed native BF16 register tables: source-only gate

No completed equivalent was found in retained native packet, bits, prefetch or direct-BF16 controls. This differs from the scalar direct construction, but a straightforward implementation does **not** establish the requested 25% instruction reduction. No compilation or GPU run is proposed on this budget.

`python3 bench/check_native_packed_bf16.py` checks all 65,536 byte/exponent pairs. It independently models `v_perm_b32(high,low,selector)` as byte selection from an eight-byte array, with independently constructed normal tables; reference uses canonical literal F32 levels × E8M0 scale followed by the exact unsigned software BF16 rounding. All pass, including signed zero. Exponents 0,1,253,254,255 deliberately retain canonical fallback; CPU NaN behavior is not a GPU exceptional payload proof. Valid normal pairs: 64,256; fallback pairs: 1,280.

For normal e, let b=e<<7. The four words contain BF16 pairs `(0,b-128)`, `(b,b|64)`, `(b+128,(b+128)|64)`, `(b+256,(b+256)|64)`. For a byte p with low/high nibbles:

```
sel = ((p&3)*0x202) | ((p&0x30)*0x202000) | 0x01000100
low  = perm(T1,T0,sel)
high = perm(T3,T2,sel)
mask = (p&4 ? 0x0000ffff : 0) | (p&64 ? 0xffff0000 : 0)
signs = ((p&8)<<12) | ((p&128)<<24)
result = bitselect(mask,high,low) ^ signs
```

The permute argument ordering and selectors are proven against byte-array semantics, not inferred from the paired construction itself. Padding/table entry 0 is genuine positive zero; sign XOR creates negative zero correctly. No F32 level lookup, multiplication or rounding remains in this normal consumer.

## Bounded opcode budget

A direct scalar-register lowering of this explicit construction needs about 14 instructions to form b, three exponent offsets and four packed words (shifts/ORs). Per pair:

| Work | Favorable instruction count |
|---|---:|
| Two selector masked multiplies + two ORs | 6 |
| Two permutes | 2 |
| Two signed one-bit extracts, masking/shift and OR to select halves | 5 |
| Two sign masks, two shifts and OR | 5 |
| BFI plus XOR | 2 |
| Total per pair | 20 |

Four pairs plus shared tables gives **94** scalar instructions before packet extraction, exceptional-arm control or LDS stores. This is an explicit feasible lowering budget, not a compiler prediction or optimality proof. The two multiplications here are integer selector assembly, not F32 weight arithmetic. Some integer operations could fuse or share; none are assumed free. The previous canonical packet region had 85 decoded VALU entries, and the failed direct scalar arm 112. A 25% reduction from 85 requires at most 63.75 entries including table construction; this straightforward packed plan does not credibly reach it. Removing dependent table loads remains useful mechanism evidence, but it cannot be converted into a speed claim or used to ignore integer population.

Thus the CPU exactness gate passes; the substantial instruction-budget gate is **not demonstrated**, and this specific straightforward design stops source-only. This is not a universal rejection of packed exponent tables or a measured slowdown. More elaborate packed-mask reuse would be a different design requiring a concrete budget, not authorization for a compile/refinement sweep. Current instrumented native GU/down sums of 69.391/41.826 s are separate limited components, not a full-engine speed forecast.
