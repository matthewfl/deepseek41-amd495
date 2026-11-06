# IREE default Q_B: source-only next discriminator

No GPU/build/tuning by reviewer. Inspect frozen ~/.cache/ds41-runs/iree-qb-compile-v2/dump/{configured_module_qb_dispatch_0.mlir,*optimized.ll,*rocmasm}; actual compiler 3.13.0rc20261016/Git89ece87b89852100c0a4ac3d515e14842d090967, distinct from researched sourceHEAD.

Exact default: StrixHalo builtin tuning spec, TileAndFuse, workgroup 128 / subgroup 32, output tile 128 × 128, K32 reduction, WMMAR3_F32_16x16x16_BF16, promote operands 0 / 1, prefetch_num_stages2, bank-conflict reduction enabled. Two LLVM shared arrays 128 × 36 BF16 each use 18,432 B total; this is one A/B tile with next global packets held in registers, not two full LDS banks. ISA has 239 VGPRs, 16 SGPRs, private bytes 0 and spills 0. No occupancy or physical bandwidth conclusion follows.

The sole loop runs 39 times (s12 initially0, s13=s12+2; compare old s12<76); a final drain performs the fortieth K32 stage. Counting lexical instructions with that multiplicity predicts the following full-work per-wave entries. These are source/ISA-derived counts, not an IREE trace or issue-cycle measurement. Dual instructions count once.

|Per full wave|IREE predicted|Retained rocBLAS ATT measured|
|---|---:|---:|
|WMMA|1280|1280|
|Global loads|320|320|
|LDS loads|1280|1280|
|LDS stores|320|320|
|Barrier instructions|80|40|
|Wait instructions|841|474|
|Other VALU|891|977|
|Global stores|128 (b16)|64 entries|

Baseline evidence already exists: ../dense-qb-rocblas-att, ../dense-qb-stage-counters and ../complete-att-instruction-comparison/qb.json. It covers exact geometry/precision and selected serving-matched Tensile variant, with 202 complete 1,280-WMMA waves, WG 128, LDS 51,200 B and private bytes 0. Its observed leading waits include vmcnt(7) immediately before global-packet LDS publication. Full trace contains a historical cutoff warning, so retain the per-wave completeness restrictions and do not claim universal trace coverage. The existing counter request domain is not DDR. No baseline recapture is needed merely to rediscover these facts.

One evidence-driven next discriminator, if root authorizes: only trace the unchanged IREE generated function using the qualified native-HIP ATT capture mechanics, preserving all current numerical checks. Require exact loaded module/native runtime identity, fixed 64 MiB, first matching dispatch, explicit ID verification, complete expected1280-WMMA waves, no overflow/retry. Partition per-wave prologue, K32 core/frontiers and final rounding/store epilogue; measure recorded overlapping wave lifetimes, successful-WMMA cadence, exact wait-PC contexts and raw fields. Compare classes against retained baseline, disclosing different invocation/context/population. Extra IREE barriers and scalar store instructions are hypotheses, not established causes. If the gap resides in the K core, this distinguishes repeated LDS-reuse/publication frontiers from packet readiness; if in epilogue, an operand-prefetch change cannot address it. This is preferable to an unmeasured tile/prefetch sweep.

The installed compiler explicitly supports --iree-codegen-dump-tuning-specs-to and --iree-codegen-tuning-spec-path in saved compile-v1/compiler-help.txt. A dispatch-specific transform tuning spec can express the observed lowering_config/translation_info (official interface: https://iree.dev/reference/tuning/). These are future mechanisms only; no alternate configuration is selected or compiled here. The emitted default already uses two pipeline stages, so recommending another stage without a traced boundary would duplicate an assumption, not establish a fix.
