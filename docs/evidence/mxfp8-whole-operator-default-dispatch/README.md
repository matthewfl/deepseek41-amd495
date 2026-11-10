# Default MXFP8 dispatch formation does not fuse producer

One compile-only source gate completed. The physical264-byte blocked decoder and canonicalBF16-round→F32 result are represented in bench/iree_qb_mxfp8.mlir. An initial source-generation typo yielded F32 from the BF16 decoder region; correcting only that mechanical type/yield mismatch produced successful compilation. Both logs are retained. No GPU execution or numerical/performance claim follows.

Default dispatch formation emits a standalone decoder writing all83,886,080bytes of BF16 W, followed by a matmul that reads it. The canonical output epilogue fuses into GEMM. Decoder resources4VGPR/11SGPR/0LDS; matmul246VGPR/16SGPR/18432LDS; both zero private storage. This fails the requested single-kernel/no-whole-W-temporary gate before runtime. It diagnoses a default dispatch-boundary obstacle, **not an architectural rejection of on-chip decode**.

Sources: configured dispatch0 has read-only memref32768x5x264xi8 and output32768x5x256xbf16; configured dispatch1 consumes memref32768x1280xbf16. ISA contains a standalone globalBF16 decoder store and a separate F32-accumulation BF16 WMMA kernel. One linked HSACO file contains both exported kernels, so binary-file count is not kernel count.

Repeated per-CTA decode cost cannot be measured or inspected in this failed candidate because decoding remains a global producer. Ownership is still immutable encodedinput plus full globaldecodedtemporary, rather than the desired originalW/poolX/graphY-only contract. No claim that the logical436MB opportunity was achieved is made. Artifact directory ~/.cache/ds41-runs/iree-qb-mxfp8-compile-v1; exact compile recipe is bench/compile_iree_qb_mxfp8.py.
