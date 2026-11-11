# Packed MXFP8 producer fusion: compiled and measured

The identity-output decoder with captured one-dimensional `tensor.extract` reads bypasses the unsupported semi-affine operand map. The configured compiler fuses decoding into the reduction/LDS path: one kernel, two 128×36 BF16 shared arrays (18,432 bytes), no full decoded-weight or BF16-output global intermediate. A separately retained token-fast workgroup remap preserves the previously qualified request locality. Physical weights remain canonical 264-byte blocks; no repacking, new quantization or persistent shadow is used.

The generated kernel uses 253 VGPRs, 16 SGPRs, no private storage/spills and a 24-byte three-pointer ABI. BF16 inputs and F32 accumulation are retained, with explicit BF16 rounding followed by F32 graph storage. Captured index operations are offset by the compiler's standard producer-tiling implementation. The compiled input and target MLIR, LLVM IR, HSACO and assembly are retained in the compile artifact named in `summary.json`.

## Numerical and complete-operation test

A model-free fixture compares against the actual current GGML MXFP8 graph using the pinned production library. Both arms consume identical synthetic quantized weights and F32 inputs and write the same graph output. The candidate charges its F32→BF16 input-conversion kernel as well as its fused operator. It borrows the graph/pool owners only while they are live on the same stream; it creates no additional device buffer.

Separate numerical-only and timed processes both exit normally under GDB and the shared GPU lock. All 67,108,864 outputs are finite and exact BF16-promoted-to-F32 values. Candidate NMSE versus the current graph is 4.775e-10; 6,739 BF16 outputs differ, max absolute difference 0.0004883. All 64 independent FP64 canonical-BF16 spots match. Current decoded-weight/input words, encoded weights/F32 inputs, pool guard and final owner refund checks pass before and after timing. This is a numerical sanity screen, not a full-model quality evaluation.

After three seconds warmup per arm, four >=1-second windows per arm use ABBA×2 order. The complete current graph averages **9.431 ms**, while the fused operator including input conversion averages **12.187 ms**: **0.774×**, failing the predeclared 1.20× gate. Every candidate window is slower than every baseline window. No production integration, full-server run or TPS gain follows.

## Next evidence needed

The assembly contains many scalar byte loads from the captured gather, unlike the original BF16 vector loads. This is a concrete lowering concern, but instruction counts alone cannot assign the slowdown to load latency. One instruction trace of this unchanged kernel can distinguish packet-readiness and issue/conversion costs before considering an explicitly packed load. No tile, precision or pipeline-stage sweep is justified by this result.

## Instruction trace of the unchanged losing kernel

The capture closes on matching ordinal 258 of 259, after 256 warm candidate calls. The captured code object matches the timed HSACO. The 18.89 MB trace fits its 64 MiB buffer. All 200 observed waves independently pass entry/end/module/range/timestamp checks, with 1,280 WMMA instructions and 80 barriers each; none are excluded.

Per wave, the fused operator executes **2,692 global load instructions and 16,056 other vector instructions**. The earlier pure-BF16 mapped kernel had 320 and 1,054 respectively at the same geometry and WMMA count, but a different LLVM backend/output contract: that comparison describes code work, not a controlled attribution of time. Current fused K32-frontier median is 7,247 raw ticks, with repeated packet waits distributed across the decode/publication chain. These waits overlap between waves and are not summed into device-idle time.

This supports one targeted source intervention: load aligned 64-bit packed code/header words explicitly, then extract their bytes, instead of letting captured byte gathers become many scalar loads. All 264-byte block and 1,320-byte row strides are divisible by eight. Numerical encoding, accumulation, geometry, raster and output boundary stay fixed. A compile gate must establish actual load reduction, no spills and unchanged on-chip-only intermediates before any GPU test. It is not a tile or tuning sweep.

## Reproduction

`python3 bench/prepare_iree_mxfp8_whole.py --output NEW_DIRECTORY` performs CPU-only preparation and compilation. The maintained generator reproduced the measured HSACO **byte for byte**. Then run `python3 bench/run_iree_mxfp8_whole.py --artifact NEW_DIRECTORY --numerical-only`, followed by the same command without `--numerical-only` only if it passes. Both use the GPU lock, GDB, finite deadline, pinned inputs/libraries and read-only telemetry. Existing output directories are never reused.
