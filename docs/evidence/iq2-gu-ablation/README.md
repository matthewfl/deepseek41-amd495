IQ2 GU ablation — source preparation only

Goal: distinguish loss in full quantized operand delivery/decode/scheduling from the existing matrix loop's realized WMMA throughput. This is not an optimization, additive time budget, production admission, or model throughput test.

One immutable copy of production mmb.cu plus an extracted, renamed copy of ONLY mmb_tile_gemm_glu; compile-time modes preserve BM128/BN128/WTM32/WTN64/K5120, eight gate/up accumulator pairs,80BK64 stages and the same wave/WMMA mapping. Fixed eight experts48..55 from the original uniform8192-token/six-route roster,128routes/expert. No codec/layout/precision change.

- Mode0 FULL: unchanged IQ2 helper plus compile-time-disabled instrumentation; must match original helper full-output bitwise AND existing independently predecoded BF16 GU bitwise. Every188,743,680 expanded BF16 gate/up word is verified against CPU canonical IQ2 row decoding, as the maintained BF16 control already does.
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


Completed baseline ablation91524: normal GDB exit0, all full-output bitexact checks and all2,949,120 perstage checksums pass. Every188,743,680 BF16 weight word CPU-verified. Same uniform8-expert/128route grid144CTAs, not whole384-expert sustained pipeline. FULL2.938921ms (48.318GF/16.44TF/s), PRELOADED1.875760ms (25.76TF/s), DELIVERY/checksum4.499041ms. These are NOT additive/subtractable phase times.

Resource receipts FULL253VGPR/PRELOADED184/DELIVERY114, all55,296B LDS, private/local0 and HIPactiveblocks1/CU. Equal active-block bound does not mean equal scheduling/register pressure. ISA FULL/PRELOADED16static native BF16WMMA instructions inside four-K16/80-BK64 loops=5120/wave; DELIVERY zeroWMMA. Full output reference on repeated canonical payload proves all80preloaded stages retained. ISA preload still performs DS fragment loads and two CTA barriers perstage; no raw-register-only roof claim. Delivery retains global packet/table loads, one perstage global64bit checksum store and volatile flat-load tile reads. Its checksum overhead/flat addressing and absentaccumulators explain why it cannot quantify isolated production codec time.

Preloaded ISA shows no next-K16 software pipeline: four ds_load_b128 gate/up fragments followed by lgkmcnt(2)→gateWMMA and lgkmcnt(0)→upWMMA; next A group follows current group's WMMA. Raw43.5TF/s is a separate register-fragment control, not guaranteed attainable here. Lower pressure, small144CTAgrid and remaining LDS/guards/barriers prevent interpreting25.76TF/s as a physical upper bound.
