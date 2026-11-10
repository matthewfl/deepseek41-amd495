# Explicit single dispatch reaches a producer-tiling obstacle

The default dispatch split is bypassable through a supported compiler phase entry: `--compile-from=executable-configurations --compile-to=executable-targets`. One explicit HAL executable places the exact physical264B decoder before the already-configured BF16 matmul, retains its128×128/K32/128thread TileAndFuse configuration, BF16 X and canonicalBF16-round→F32 epilogue, and changes only the W input binding to immutable packed bytes. Source is bench/iree_qb_mxfp8_explicit.mlir. The receipt contains the exact CPU-only compile command.

The single compile fails: **83,902,464bytes shared memory requested,65,536byte limit**. The excess equals full83,886,080byte decodedW plus16,384byte operand staging. Thus simply placing this decoder in one dispatch does not cause its blocked generic→collapse producer to tile into the matmul's LDS reduction window. No runnable kernel, resource/ISA success, numerical validation or performance result was produced. No GPU work occurred.

This isolates a second compiler-lowering obstacle, not a rejection of on-chip decoding. The default frontend made two dispatches; the explicit boundary makes one but exposes missing producer tiling before operand promotion. Another source form or precise transform strategy would require a separately reviewed compiler intervention. This bounded attempt did not alter matrix geometry, decoder arithmetic, output boundary, tuning flags or production runtime.

Physical storage and immutable ownership remain as in the source proposal: sourceW packed264B blocks, currentBF16X and graphF32Y. The desired transient-only on-chip W contract was not achieved because the compiler attempted wholeW shared allocation. Artifact directory ~/.cache/ds41-runs/iree-qb-mxfp8-explicit-v1 preserves the actual diagnostic.

## Targeted direct-2D producer repair

A separately authorized single repair removed collapse_shape and decoded directly into logicalW[m,k]. Code indexing is `(m,(k floordiv256)*264+(k mod256)+8)`; scale indexing is `(m,(k floordiv256)*264+((k mod256) floordiv32))`, from the same encoded[m,1320] input twice. Geometry, precision and decoder body are unchanged. Source: bench/iree_qb_mxfp8_explicit_2d.mlir.

The compiler rejects producer tiling explicitly: `linalg.generic op tiling is not supported for the semi-affine indexing map: only a single iteration dimension divided by a positive constant step can be tiled over a tiled dimension`. This narrows the failure from wholeW shared allocation to the packed264-byte indexing map's tileability. No kernel/ISA or runtime result was produced; no GPU execution. Artifact directory ~/.cache/ds41-runs/iree-qb-mxfp8-explicit-2d-v1 retains the full diagnostic. No further source forms or tuning sweep were attempted.
