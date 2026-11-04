# One existing native GU geometry candidate: rejected

No major whole-operator gain; no production integration or further tuning. One private template reuse changed native BIG fused GU from BM64/BN128/WTM32/WTN32 to BM128/BN128/WTM32/WTN64, halving output tiles. Small/native down/compact arithmetic and all five existing DS41 compiler feature flags remain unchanged. Native GU uses the same -4,true,true decoder/WMMA/activation/quantization engine. Main source/libraries were not modified.

Exact paired codeobject resources:

| Native BIG GU | VGPR | LDS bytes | Private bytes | Spills |
|---|---:|---:|---:|---:|
| Baseline BM64 | 152 | 36864 | 0 | 0 |
| Candidate BM128 | 217 | 55296 | 0 | 0 |

Small remains90VGPR/27648BLDS. The earlier SDKv2 dispatch reports224VGPR for its baseline kernel; that is not the paired codeobject comparison and is excluded from conclusions. Current root HIP library hash matches frozen baselinea6d0e88aae2e85211df96e19ae7cd99395f5313ccf84592694cc33239ff89fa2. LDS fits64KiB but registers and LDS increase.

Actual current GGML operator, D5120/H2304/E384/R6, four independently owned2048row inputs versus packed8192, including input/ID/routing/shared packing, grouping, GU+activation+down, combine and output scatter under HIP capture.48native experts/336compact experts. Native six-address weights AND actual scale payloads are extracted from official layer0 safetensor spans:902430720bytes, index/header/file identity/shape/offset checks and percomponent SHA256 recorded. Compact payloads retain the established deterministic distinct IQ2_XXS/Q2_K fixture. This is synthetic activation/routing/shared input, not full-model or model-quality qualification.

| Roster / native routes | Baseline split ms | Baseline packed ms | Candidate split ms | Candidate packed ms | Packed A/B gain |
|---|---:|---:|---:|---:|---:|
| Uniform /12.5% | 515.312317 | 248.197556 | 513.126953 | 241.607178 | 1.0273x |
| Common hot skew /33.36% | 579.385864 | 354.245209 | 579.813171 | 337.601746 | 1.0493x |
| Disjoint96 /12.5% | 258.111389 | 266.997406 | 260.389679 | 277.322510 | .9628x |

All internal split/packed/replay comparisons have NMSE/maxabs0 and bitexact outputs. Cross-library `cmp` of all three full output matrices503316480bytes also returned0; matching SHA25673837d4ba19ba6084ffb732a1287e98a194d4af4c31f7dba3d8b56c719bd2c96. This is stronger than comparing output checksums only. Allocation and scratch counts appear in raw logs; includes all384baseline compact payloads plus48native overlays, matching resident baseline+hot ownership style. Fixture coexists with both execution plans and is not serving workspace proof.

Seven alternating samples, first2discarded, median5; one baseline process followed by one candidate process under one exclusive shared flock, with no other heavy CPU/GPU work. Small sequential-run clock effects can explain a few percent; do not interpret these as definitive regression/optimization wins. The candidate fails the requested major-gain criterion without a tuning sweep.

Using the actual20full-FFN old-prefix causal layers only, baseline FFN-only arithmetic throughput is approximately1650TPS uniform or1156TPS skew, before attention/shared dense/HC/Engram/transport and bounded late-layer exceptions. These are fixture-derived operator budgets, not hardware caps or whole-prefill predictions. The earlier allcompact8192result222ms does not establish a1600TPS whole-model path when active native mixtures and other stages are included.

Reproduction assets: maintained `build_prefill_ffn_bn32.py --geometry native-big`, `extract_prefill_native_payloads.py`, extended `run_prefill_ffn_four_chunks.py --member-rows2048 --native-experts48 --native-payload-dir... --output-dump...`; exact accepted combined shell command in run.sh, compiler/link substitutions and hashes in variant-build.json. Codeobject extraction uses objcopy .hip_fatbin, clang-offload-bundler targethipv4-amdgcn-amd-amdhsa--gfx1151, then llvm-readobj --notes. Payloads, binaries and1GBoutput dumps remain in machine-local cache, not committed. GPU lock released immediately after terminal; root can run full-model qualification separately.
