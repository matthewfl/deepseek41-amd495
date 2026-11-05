# Private AMD stage8 BF16/F32 adaptation

Source [AMD RDNA GEMM blog](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html), repository origin and original file hashes in origin.json. Copyright all rights reserved; downloaded/adapted source retained privately in ~/.cache/ds41-runs/amd-bf16-stage8, NOT redistributed here or integrated into runtime. Our standalone harness and source/binary hashes are preserved. No libraries installed or production modifications.

Adaptation: gfx11 fragment half16→short16 raw BF16 bits; accumulator half16/opsel-even→float8; F16/F16 WMMA→BF16/F32 WMMA; store acc[i] RNE BF16 rather than acc[2*i]. All memory movement remains bitwise16bit, existing interleaved copy/prefetch/scheduling unchanged. Only stage8 128x96x64,2x2waves launched. Compiler supports resource-buffer builtins unchanged. Initial compile succeeded but combined HIP/object link misparsed object as source; separate compile/link fixed driver, no kernel compatibility patch.

| M,N,K | rocBLAS ms | stage8 ms | rocBLAS TF/s | stage8 TF/s | speedup |
|---|---:|---:|---:|---:|---:|
|4096,4096,4096|7.25088976|6.16551273|18.95477080|22.29156915|1.17604003|
|5120,2048,8192|8.73293283|8.78360683|19.67250811|19.55901433|.99423084|
|2304,256,5120|.30687952|.35563255|19.68133227|16.98325337|.86291178|

Same deterministic BF16 operands, TN layout, BF16 output/F32 accumulation. Uniform pseudorandom values on1/128 grid within[-1,1]; each implementation sustains≥600ms over10-launch event windows, rocBLAS followed by candidate, unchanged power policy, no clock telemetry. Setup/conversion/validation excluded, operations2MNK. These are isolated GEMM results, not routedFFN pipeline/model results. Precision checks fullfinite, fulloutput NMSE vsrocBLAS <5e-11 (tiny rounding-boundary differences, NOT bitwise),64 independent FP64dots roundedBF16 exact per shape. This input grid provides bounded deterministic checks, not fullmodel quality validation. Gdb normal exit session79046; GPU lock released.

Active stage8:215VGPR,32,256B LDS, private0, VGPR/SGPRspill0; ISA contains BF16/F32 WMMA. Other template instantiations in metadata were never launched; gfx12-tuned192x224 should not be mistaken for active geometry. The215VGPR remains substantial versus raw WMMA73, plausibly constraining occupancy, but no component profile establishes sole cause. One square gain, no representative-shape gain; reject integration or further broad tuning. Raw45TF/s remains an instruction-only reference, not a fullGEMM promise.
