# Profile-driven packed-word lowering: fewer loads, still slower overall

The preceding byte-gather trace identified 2,692 global loads and 16,056 non-matrix vector instructions per wave. Explicit aligned 64-bit code/header loads alone did **not** reduce the compiled load count: 108 static global loads remained. Folding the fixed eight-element lane-index intrinsic to its literal values also left 108 loads. Both versions were stopped before GPU execution.

## Precise compiler intervention

For this frozen 128×128/K32/128-thread mapping, a thread decodes eight consecutive K elements starting at an eight-element boundary. Their code bytes occupy one aligned 64-bit word; their scale bytes occupy one aligned eight-byte scale header. The canonical 264-byte block and 1,320-byte row strides preserve alignment. Thus each captured eight-lane **word** gather has the same pointer in every lane.

The preparation tool checks all 40,960 packets for the first and last row tiles, checks intermediate row-tile alignment and source bounds, requires all-true masks, and replaces exactly 16 matching word gathers with one scalar load and a broadcast each. This is a deliberately shape-specific compiler rewrite; it is not a valid transformation for arbitrary gathers. Decoder arithmetic, tensor geometry, request raster, F32 accumulation and BF16-round→F32 output semantics remain unchanged. No model storage is repacked.

Compiled global loads fall **108→24**, non-matrix vector instructions **1,236→1,146** (static whole-function counts), and VGPRs **253→249**. The kernel retains 18,432 bytes shared storage and zero spills/private bytes. These instruction reductions are not timing percentages or measured DDR savings.

## Full numerical and complete-cost result

Separate numerical and timed runs exit normally under GDB with pinned libraries, immutable inputs, pool guards and owner refund checks passing. All 67,108,864 outputs are finite, with exact BF16-promoted-to-F32 storage. The error statistics versus current GGML match the byte-gather case: NMSE 4.775e-10, 6,739 differing words, max absolute difference 0.0004883. All 64 FP64 canonical-BF16 spots match. Equal summary statistics are not claimed as a direct bitwise comparison between the two generated kernels.

The matched complete current GGML graph averages **9.402 ms**; packed-word fusion including F32-input conversion averages **10.826 ms**. Its **0.868×** result fails the 1.20× integration gate. Every candidate window remains slower than every baseline window. The earlier byte-gather candidate averaged 12.187 ms in another paired run; this suggests useful lowering progress, but those two candidate timings are not a same-run causal speedup measurement.

**Close this implementation without integration or a full-server run.** Removing intermediate traffic and most redundant load instructions did not make this decoded-on-chip GEMM faster than the current complete operator. Remaining matrix/codec/operand scheduling cost cannot be assigned to DDR saturation. No serving TPS improvement is claimed.

Reproduce compilation with `python3 bench/prepare_iree_mxfp8_whole.py --packed-words --output NEW_DIRECTORY`, then use the numerical-only and normal whole-operator runners documented in the preceding evidence directory. No model needs to be loaded.
