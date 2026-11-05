# Lossless BF16 magnitude-table GU control: source checkpoint

Source only, no build/GPU. Distinct from the closed F32-scale nibble control: weight consumer now performs no F32 magnitude conversion, multiplication or software BF16 rounding. GU activation arithmetic, ascending K16 accumulation, original geometry, BF16 hidden edge, fallback/Q2/combine remain unchanged. No new numerical policy or production source change.

Each256-weight block holds128B of nibble codes plus8 groups ×8B of BF16 magnitude tables =192B. Each group stores BF16 of the original associated F32 scale multiplied separately by8,25,43, plus a zero padding halfword. Sign is applied AFTER BF16 rounding by XORing bit15. Root CPU proof ae0c0e6 confirms all6,094,848 finite-F16/subscale/signed-magnitude cases, including signed zeros. The actual inverse oracle explicitly rejects nonfinite F16 source scales; this is a benchmark-supported domain, not a production request policy. Actual GPU tables must match all three canonical CPU BF16 values AND the padding halfword bitwise.

For a code byte holding two nibbles, selectors are `[2*(code0&3),2*(code0&3)+1,2*(code1&3),2*(code1&3)+1]`. `amdgcn_perm(tableHi,tableLo,selectors)` returns two BF16 values. XOR mask is `(pair&4)<<13 | (pair&64)<<25`; a uint32 store writes the two LDS halves. Per eight weights: four permutes and four packed sign XOR/stores. No signed integer conversion, weight F32 operations or new activation quantization. Code3/7 are not valid encoded weights; all36 valid signed pairs are independently checked, plus28 padding combinations to validate the byte primitive. Canonical CPU code construction only emits0/1/2/4/5/6.

Consumer prefetch carries code+two table words (24 scalar payload words across4rows×2GU) versus16 for the F32-scale control. Register pressure is a genuine risk; actual compiled zero-scratch/resource/ISA gates are still outstanding. Row stride derives from sizeof(block):3840B. Eight-byte table alignment and sixteen-byte blocks are explicit. There is no full expanded BF16 weight owner.

Hot48 additional owner:849,346,560B, retaining baseline weights. GPU descriptors and full repacking are paid EVERY candidate invocation:291,962,880B original reads plus849,346,560B writes. The actual snapshot's hot48 has32,304routes and281 BN128 tiles: its minimum representation reads increase from1,709,199,360B to4,972,216,320B. New hot reads plus pack alone imply about24.95ms at245GB/s, excluding fallback/activation/output traffic and cache effects. This does not prove the candidate cannot improve the roughly150ms GU baseline, nor predict a gain; repeated traffic remains, larger bandwidth demand can erase removed codec work.

The previous independent permute, synthetic grid/sign/subscale/diverse scale, per-expert chunked full canonical actual weight/inverse packing, and full hidden/final bit comparisons are retained. One47,185,920B GPU decode owner at a time avoids a2.26GB expanded shadow. Owner summation/cap checks and same allocations both arms remain; this is not production admission proof. Paired timing includes descriptor+pack+all GU, then same down/combine; no amortized cache or host readback inside timing.

Generate source (no compilation):

```sh
python bench/prepare_iq2_nibble_actual.py --bf16-tables \
 --baseline "$HOME/.cache/ds41-runs/actual-q2-register-dm-scalar" \
 --output "$HOME/.cache/ds41-runs/actual-iq2-bf16table-source"
```

Generated `nibble-actual.cu`, `bf16table-actual.inc` and plan hashes are isolated in that new directory. Original F32 control artifact directory/includes remain untouched. New device source is `bench/iq2_bf16table_device.inc`; generation reuses the maintained actual-roster harness and helper rather than copying another framework. Build/GPU await source review and coordinated release.
