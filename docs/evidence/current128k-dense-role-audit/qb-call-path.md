# Q_B serving call versus frozen counter fixture

Source-only follow-up to cd4110fb; no build/GPU execution.

The serving Q_B is **ordinary GemmEx**, not the batched API. `deepseek4_graph.cpp:2470–2502` forms one `[1280,32768]` MXFP8 weight times contiguous normalized F32 `[1280,2048]` input. Default prefill precision and no head split yield one output `[32768,2048]`. In `ggml-cuda.cu:3987` the MXFP8 branch returns through `ggml_cuda_op_mul_mat(...ggml_cuda_op_mul_mat_cublas...)`. Its higher-dimension loop at3074 has one iteration for this 2D matrix; the callback at2692 executes GemmEx. The independent batched template at3373 is bypassed by the earlier MXFP8 return. Eight-group output A also takes that higher-dimension loop; it does not establish Q_B strided-batch use.

Exact HIP arguments, after `vendors/hip.h` aliases:

|Argument|Serving|Frozen check_ck_wmma_dense first baseline|
|---|---|---|
|API|hipblasGemmEx|hipblasGemmEx|
|transpose|T,N|T,N|
|M,N,K|32768,2048,1280|same|
|lda,ldb,ldc|1280,1280,32768|same|
|A/B/C type|HIP_R_16BF each|same|
|compute|HIPBLAS_COMPUTE_32F|same|
|alpha,beta|host float1,0|same|
|algorithm|HIPBLAS_GEMM_DEFAULT|same|
|solution index/flags|none exposed by this call|none|

`CUBLAS_GEMM_DEFAULT_TENSOR_OP` is an alias of HIPBLAS_GEMM_DEFAULT, not an extra tensor flag; HIPBLAS_R_16B aliases HIP_R_16BF in installed hipblas.h. Backend SetMathMode is a HIP no-op. Backend sets its explicit stream on a lazily created handle; frozen fixture uses its newly created handle/default stream. Neither source sets an explicit workspace, atomics mode, or pointer mode for these calls. The BF16 buffers have byte leading strides2560,2560,65536; matrix storage lengths83,886,080 /5,242,880 /134,217,728 bytes. There is no batch stride argument in this API.

Serving operands are freshly written by exact MXFP8-to-BF16 and F32-to-BF16 conversion kernels into pool scratch. The pool's admitted two-region allocator charges each request to4096-byte boundaries (`pool-sizing.h`, `pool-two-region.h`); offsets are page multiples relative to its physical arena. Depending on provider allocation, arena backing can be device allocation or admitted locked noncoherent host mapping. This is a source-supported possibility, not a claim about the measured Q_B pointers. Frozen operands/output are separate hipMalloc allocations loaded from host. Actual pointer values, pointer attributes, arena backing and handle history were not recorded in the serving kernel CSV. Consequently their exact alignment/backing cannot be recovered from a symbol or the source alone; no pointer misalignment explanation is proven. Both layouts satisfy the same vector-friendly row strides.

**Correction after full-symbol verification:** all four selected serving Q_B dispatches and the actual-GGML control use the identical SIA1/SU32/SUM0/SUS256/MKFGSU256 kernel. The earlier SIA3/SUM256 description was a mistaken prose inference, not a difference established by the trace. SUM0 is distinct from SUS256 and MKFGSU256. No serving-versus-fixture algorithm difference remains in these samples. Backing/cache/power and warm-order scope differences still prevent calling a model-free counter measurement a direct serving DDR measurement.

## Smallest controlled reproduction

Reuse the maintained `bench/mxfp8_partition.cpp` graph construction/upload pattern for a single actual GGML MXFP8 Q_B op atK1280,M32768,N2048 (one contiguous2D group), without its q5 partition/reference loop. Use the current immutable backend libraries. Keep default precision, exact MXFP8 weights and F32 activations, same backend stream and conversion/output promotion. Independently compare the result to canonical decoded/rounded BF16 operands through the existing ordinary hipblasGemmEx baseline; preserve the FP64 sampled oracle and full BF16/F32-boundary comparison. This avoids guessing an algorithm from the library API.

First trace one complete op and record full symbol, conversion packet, grid, library hashes/environment, pointer values modulo256/4096 and hipPointerGetAttributes for all three scratch operands at the actual call. A bench-only scoped observer or debugger breakpoint at the existing call can obtain these facts; no global policy change or tuning is needed. If the graph uses its legacy unadmitted pool, explicitly report that difference: it is a first API/stream/conversion control, not a full production allocator reproduction. To match admitted backing, use the existing model-free actual packed graph fixture/provider, selecting its Q_B dispatch rather than fabricating pool receipts.

After emitted full symbol and geometry are confirmed, repeat the same two calibrated GCEA request counters on that dispatch and compare to existing589.6MB read/134.2MB write/6.654ms fixture. The completed control reproduced the selected serving symbol exactly; do not force a solution index, switch to strided batching, or search algorithms. Separate whole-op conversion/promotion time from GEMM interval. This experiment tests applicability of the bandwidth budget, not a proposed speedup.
