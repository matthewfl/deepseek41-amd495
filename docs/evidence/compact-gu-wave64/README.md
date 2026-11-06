# Canonical compact GU wave64: feasible, no material improvement

One private BM128/BN128/WTM32/WTN64 discriminator passed all numerical gates,
with no reliable relevant timing gain. Production dispatch/source is unchanged;
there is no next geometry or wave-width sweep and no model run follows.
The [source gate](../../design/compact-gu-wave64-source-gate.md) explains exact
lane ownership, cooperative packet coverage and physical register accounting.

| Compiled actual kernel | Threads | Wave size | Logical VGPR | Normalized allocated words/wave | SGPR | LDS | Private/spills |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current compact GU reference |256|32|253|264|46|55,296|0|
| Private redistributed GU |512|64|156|312 (=2×156)|55|55,296|0|

The wave64 resource hypothesis was feasible: two workgroups need4×312=1248
normalized words/SIMD and110,592B LDS/WGP. However, both layouts have **four
resident logical WMMA waves/SIMD** at two workgroups. Doubling equivalent lanes
does not double independent WMMA chains. Input operands still use8words each,
repeat four ways across lanes, and logical fragment LDS requests per CTA double.
The compiled candidate contains16static BF16 WMMA instructions with4-word
accumulators. Disassemble with `--mattr=+wavefrontsize64,-wavefrontsize32`:
default objdump otherwise prints misleading8-word accumulator ranges. There
are zero real scratch instructions. Root's separate minimal capability compile
is not used as a numerical or performance oracle.

## Complete-operation qualification

Both q128 and q341 processes exited normally under GDB `--return-child-result`,
inside one exclusive shared GPU lock. The tracked wrapper retained the lock
and could kill/reap known descendants on timeout; no timeout occurred.
Weights are deterministic random nonrepeated canonical IQ2_XXS payloads with
valid per-block scales, and activations vary over all K5120 values. Each
scenario fully checks188,743,680 expanded BF16 weight words against independent
CPU row decoding. Full GPU F32 GU results and BF16 hidden edges match bitwise
between wave32, wave64 and a separately CPU-decoded BF16 weight GEMM control.

q128 compares9,437,184F32 bytes and4,718,592BF16 hidden bytes; q341 compares
25,141,248F32 bytes and12,570,624hidden bytes.32 independent FP64 dot/SwiGLU
spots per scenario give NMSE3.13e-10 and2.52e-10. All F32 outputs are finite and
nonzero. Weights, activations, source/destination maps, bounds and descriptors
are checked immutable before and after timing. The original clamp/SwiGLU and
BF16 output edge remain included. No repeated first-K tile is used.

q341 is a **synthetic uniform341-route count**, with a final85-route tile. It
exercises a realistic tail count but is not an authenticated heavy-roster or
full384-expert runtime replay. The private entry uses contiguous valid canonical
weights; it does not qualify production adaptive pointer/format-owner contracts.

## Hidden-only ABBA timing

Validation stores both F32 and hidden BF16. Warmup/timing sets the runtime
`store_f32=false` for **both** arms, matching normal compact GU's hidden-only
output contract. Each arm has three initial warmups; four ABBA windows each
last at least300ms. No profiler, GPU reset, power-policy change or wait-policy
override was introduced. The runner's environment and frozen code/binary hashes
are in `receipt.json`; the backend DSOs are private copies, not overwritten
production libraries.

| Synthetic query count | W32 window means ms (A,A) | W64 window means ms (B,B) | Ratio of arm means |
|---|---|---|---:|
|128|3.16646,3.17200|3.14765,3.15542|1.00562×|
|341|7.91226,7.08637|7.80675,7.51804|0.97872×|

The first result is about0.56%, insufficient as a material opportunity. The
second has substantial baseline drift, so it does not establish a precise
slowdown, but also supplies no reliable gain. These isolated kernel/epilogue
event timings are not complete adaptive FFN throughput or serving TPS.

Initial compile attempts failed because a copied prefix included unrelated
wave32-only Q8 headers and an unused helper depending on them. Removing only
those unused declarations fixed TU isolation; the candidate algorithm stayed
the same. The first fixture build stored dual outputs during timing; before
any GPU execution one host-only rebuild switched both timed arms to hidden-only
and added map immutability checks. Candidate object/code remained unchanged.
No register clamp or spill-rescue tuning was performed.

Reproduction uses `bench/prepare_compact_gu_wave64.py --compile`, then
`bench/build_compact_gu_wave64_fixture.py`, with the same build/output arguments
in retained plans. After separately coordinating GPU ownership, `run.py` runs
only q128/q341 under GDB. The retained source and receipts authorize no automatic
new experiments. Conclusion: resource feasibility confirmed; this redistribution
is closed as a performance candidate on the tested operation.
