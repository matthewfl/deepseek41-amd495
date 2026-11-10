# Profile-driven Q_B workgroup raster control

CPU compilation gate passes. The previous transpose flag was ineffective; this control explicitly changes only the flattened workgroup-ID mapping. The LLVM23 within-pair ISA differs in exactly two scalar shift instructions; all subsequent instruction bytes, descriptor extents/flags, matrix arithmetic, prefetch schedule, and canonical BF16 output stores are identical. See compile-gate.json for exact pins and differences.

Original LLVM24 remains a separate reference. It is not claimed equivalent in instruction scheduling/resources to LLVM23: original239VGPR/16SGPR versus both controls244VGPR/20SGPR. Within-pair controls have identical resources and no spills.

The mapping changes weight-fast traversal (256 weight tiles) into token-fast traversal (16 token tiles) without changing the matrix dimensions or operand layout. It tests whether cross-workgroup weight reuse improves the profiled staging stalls. It does not assume DRAM saturation or guarantee cache residency.

Compatibility edits are restricted to removing four optimizer promise annotations and widening three positive constant descriptor extents to the older intrinsic's i64 API, including its declaration/name. All extents fit 32bits; emitted gfx1151 descriptor words remain identical, with stride0 and flags822243328. No floating-point operation, type, or boundary is changed.

Prepared native-HIP host loads original LLVM24, LLVM23 baseline, and LLVM23 remapped modules into one process, with the same deterministic BF16 operands and rocBLAS F32-accumulation/BF16-output control. Every arm must pass full67,108,864-element CPU-reference comparisons,64FP64 checks, immutable inputs and guards before/after timing. Planned bounded timing uses32seconds aggregate warmup, then three order-reversed650ms windows per arm with read-only frequency/power sampling, flock and GDB. No GPU execution has occurred at this gate. Actual artifacts/host are under ~/.cache/ds41-runs/iree-qb-late-raster-v1; the original module remains frozen under iree-qb-compile-v2.
