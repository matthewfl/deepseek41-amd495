# Q_B workgroup transpose: source-only gate

The single existing-compiler `--iree-codegen-reorder-workgroups-strategy=transpose` control does not change this kernel. Both optimized LLVM IR and HSACO are byte-identical to the frozen original (see identity.json). No GPU experiment was run or is justified for identical code. Production dispatch is unchanged.

The original Q_B has 4096 linear X workgroups: weight tile `(id & 255)`, token tile `(id >> 8)`, each 128 elements. Consecutive logical IDs traverse 256 weight tiles (83,886,080 bytes over the complete K dimension) before reusing weights at another token tile. This exceeds the advertised 32 MiB MALL; the ordering establishes a locality hypothesis, not a measured cache miss rate or guaranteed hardware dispatch order.

The primary WorkgroupReordering.cpp source at IREE commit 9b906db8e3930074b62ea5deb9e5623eb6a60cae requires exactly one X and one Y workgroup-ID operation. Its transpose computes linear=y*countX+x, then newX=linear/countY and newY=linear%countY. This kernel has only a flattened X ID, so that supported two-dimensional transformation does not apply. Installed source-preprocessing/transform-library hooks act before the late flattened ID; no straightforward late-ID hook was identified within this bounded audit.

A future separately reviewed pure mapping control would replace the flattened ID p with `((p & 15) << 8) | (p >> 4)`, leaving operands, arithmetic, BF16 output boundary, workgroup size, and grid unchanged. It must first prove the intended LLVM/ISA-only mapping delta and unchanged resources, then pass the existing complete numerical/oracle gate before paired GPU timing. This document does not authorize or implement that transformation.

Artifacts: ~/.cache/ds41-runs/iree-qb-transpose-source-v1 contains the exact compile command, original primary source, compile log, VMFB, optimized IR, assembly, and binary. The command uses the original qb.mlir and original installed compiler; only output paths and the one transpose flag differ. Compile process 3705 exited normally with status zero. No new compiler, matrix layout, precision, tuning sweep, or runtime modification was introduced.

## Authorized late-ID paired compiler gate

A subsequent explicitly authorized control preserved frozen LLVM IR verbatim for one arm and replaced only the workgroup-ID assignment with `((p & 15) << 8) | (p >> 4)` for the second. Installed AMD LLVM22 failed to parse the untouched baseline at line1802: `nocreateundeforpoison` is unsupported (`unterminated attribute group`). Following the instruction to reject unsupported IR rather than patch operations/attributes, compilation stopped before code generation. No mapped-arm compile, linker operation, GPU initialization, or timing occurred. The baseline/mapped inputs and exact failure receipt are retained in ~/.cache/ds41-runs/iree-qb-late-raster-v1. This closes this compiler22 route without testing the locality hypothesis itself.
