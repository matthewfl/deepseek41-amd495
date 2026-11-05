IQ2 GU ablation — source preparation only

Goal: distinguish loss in full quantized operand delivery/decode/scheduling from the existing matrix loop's realized WMMA throughput. This is not an optimization, additive time budget, production admission, or model throughput test.

One immutable copy of production mmb.cu plus an extracted, renamed copy of ONLY mmb_tile_gemm_glu; compile-time modes preserve BM128/BN128/WTM32/WTN64/K5120, eight gate/up accumulator pairs,80BK64 stages and the same wave/WMMA mapping. Fixed eight experts48..55 from the original uniform8192-token/six-route roster,128routes/expert. No codec/layout/precision change.

- Mode0 FULL: unchanged IQ2 helper plus compile-time-disabled instrumentation; must match original helper full-output bitwise AND existing independently predecoded BF16 GU bitwise. Every187M expanded BF16 gate/up word is verified against CPU canonical IQ2 row decoding, as the maintained BF16 control already does.
- Mode1 PRELOADED-LDS: real first-stage quantized weights/activation loaded/decoded to ordinary LDS once, then repeat the identical WMMA K loop80times with the same eight gate/up accumulator pairs, two original CTA barriers/stage and original SwiGLU/output stores. No later global/decode work. Full output must match an ordinary original GU on canonical quantized weights/activations whose first64K slice is repeated across5120K; no synthetic constant-zero fragment. Still includes initial delivery and epilogue. K-order/WMMA instruction count identical, operand-delivery registers can die earlier: report resources rather than pretend occupancy equal.
- Mode2 DELIVERY/DECODE: same load_regs/store_lds pipelining and stage barriers, replacing WMMA with weighted integer checksums of ALL decoded gate/up/activation BF16 words. Volatile tile reads and globally visible checksum for every stage/thread prevent dropping stages or decoded values. All checksums compare bitwise with a separate global-BF16 reference whose words were CPU-verified. It intentionally removes accumulator pressure and adds checksum work/global stores, so cannot be subtracted from full runtime to derive codec cost.

At this exact grid, checksums144tiles×80stages×256threads×8B=23,592,960B. This extra traffic and integer work are explicitly diagnostic overhead, not production savings. Standard output~9MiB, expanded BF16 weights360MiB and repeated payload/input controls remain temporary diagnostic allocations only. No owner/admission claim.

All outputs/checksums read back in full; mode0/1 finite and bitexact gates stop timing on failure. Four rotations of modes with warm HIP events; independent timing and resource receipts. HIP function attributes/occupancy report per-mode registers, LDS, local memory, active blocks/CU. Resource differences and checksum/initial-load/epilogue overhead make runtimes bounds/controls, NOT exact additive phase costs. After compilation, ISA must confirm native BF16 WMMA in mode0/1 (expected64WMMA/body×80=5120/wave), absent in mode2, and observable delivery stores retained; no DCE inference from source alone.

```
# Source only; permitted during unrelated live GPU work:
python3 bench/prepare_iq2_gu_ablation.py --build /home/llm-server/ds41-adaptive-runtime/build/server --output ~/.cache/ds41-runs/iq2-gu-ablation
# ONLY after explicit release; one private HIP TU, existing paired shared libs:
python3 bench/prepare_iq2_gu_ablation.py --run --build /home/llm-server/ds41-adaptive-runtime/build/server --output ~/.cache/ds41-runs/iq2-gu-ablation
```

Default preparation executed successfully, no compiler/GPU/tool initialization. Build/run driver acquires shared flock nonblocking; compile180s/link30s/GDB180s limits. No production source edits or duplicate early-lookup candidate modifications. Runtime/binary evidence must follow before any attribution conclusion.
