# Address-only BF16-table AoSoA control: source checkpoint

Source only; no compile/GPU. Previous F32 and BF16 row-major artifact directories/includes remain unchanged. This changes only addresses in the qualified BF16-table control. Same849,346,560B additional hot48 owner,192B records, original GU geometry/K16 order, selector/sign/store arithmetic, Q2/fallback and full timed GPU classification/repack. There is no new buffer, extra pass, input gather or amortized packing cache.

A record now holds four rows ×K64:128B codes plus64B tables. Each role/expert plane remains46,080 records (8,847,360B). Consumer stripe is `(row/4)*80+ks`, code index `(row%4)*8+parity*4+il`, table index `(row%4)*2+parity`. Wrapper M bases remain `m0*20` records because all BM128 tile bases are divisible by4. The old nominal row-stride argument is still derived from sizeof(record); this helper's new load addresses explicitly use four-row stripes instead of row stride.

GPU packing preserves original `(row,kb,group)` work ownership and arithmetic; destination stripe is `(row/4)*80+kb*4+group/2`, table `(row%4)*2+group%2`, code `(row%4)*8+(group%2)*4+il`. Every code/table location has exactly one writer. Role/slot plane offsets and source GGUF addressing remain unchanged. The decoder oracle reconstructs canonical role/row/K-major output instead of returning physical stripe order. CPU inverse checks use original canonical raw rows to check each independently indexed physical stripe's table/code contents; all full actual BF16/hidden/final bit checks remain required.

`bench/iq2_bf16table_aosoa.py` contains asserted address-only transforms plus a full-plane CPU bijection test. It passes1,474,560 code-word addresses and368,640 table-pair addresses, checking complete coverage/no collision, canonical-output inverse address and all18 wrapper M offsets. The consumer `nibble_store8` function is byte-identical to the prior BF16-table control (SHA256 `917a872abd4a24462bc938478b82cee15a2bbdec84deb20fb7f9336a3dd41f2c`). No changes to magnitude rounding, selector ALU, sign XOR or invalid-code policy.

Rationale is the prior measured expanded hot-read traffic plus audited line coverage. The supplied per-CTA80K address audit predicts line-sum changes32B20480→15360,64B20480→7680,128B20480→6400, while unique payload stays491,520B/role. These are address-footprint counts, NOT predicted DDR-byte or timing reductions. Caching, coalescing, resource changes, and pack writes require actual qualification. There is no gain claim.

Generate without building:

```sh
python bench/prepare_iq2_nibble_actual.py --bf16-tables --aosoa \
 --baseline "$HOME/.cache/ds41-runs/actual-q2-register-dm-scalar" \
 --output "$HOME/.cache/ds41-runs/actual-iq2-bf16table-aosoa"
```

Generated code, physical-layout helper, canonical host oracle, source hashes, build commands and `aosoa-layout.json` are isolated in the new output. Existing artifact directories were not regenerated. Compile/resource/ISA review, then all primitive/actual-weight/hidden/final checks, then fully charged paired timing are outstanding. No production integration follows from this source checkpoint.


## Single-build resource/address ISA gate

Authorized compile/link88234 completed0 under exclusive flock; no GPU execution by this agent. Actual candidate256 logical VGPR (row-major BF16-table255),55,296B LDS, private0, spill metadata0 and zero actual scratch instructions. Same wave32/WGP mode1. No occupancy gain claim. Original compact baseline remains253VGPR/private0.

Full static candidate instruction count remains5537, including64perm and16WMMA, and identical F32 conversion/multiply/software-rounding opcode counts to the prior BF16-table control. Opcode-count differences concern integer addressing/control scheduling, not numerical arithmetic. Actual ISA shows tid>>5 (=row/4), multiplied by0x50 (=80 records) then0xc0 (=192B); code OR3 combines `(row%4)*8|parity*4|il`, shifted2; table index `((row%4)*2|parity)<<3`, loaded at offset128. The K-loop advances192B records. Slot stride0x10e0000 (17,694,720B), up-plane offset0x870000 (8,847,360B), and M-tile offset0x78000 (491,520B) match source. These prove changed addresses, not measured DDR traffic or coalescing performance.

Source hash matches plan. Frozen artifact directory contains object/codeobject, library pair, compile.log, resource metadata, full ISA, candidate.s/baseline.s and opcode counts. Parent-owned GPU numerical/paired timing/counter gates remain outstanding. No code tuning or further builds from this receipt.
