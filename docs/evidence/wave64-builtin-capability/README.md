# Installed gfx1151 wave64 BF16 WMMA capability

A minimal kernel compiled successfully with the current production HIP command
plus `-mwavefrontsize64`. Its actual device assembly contains one native BF16
WMMA instruction with eight-register A/B fragments and a four-register F32
accumulator. Metadata reports wave64,21 logical VGPR,zero LDS and zero private
storage. The compiler run used the shared build/GPU lock; no GPU program ran.

This proves compiler/device-code generation only. Input/output lane mapping,
matrix correctness, residency, throughput and applicability to compact expert
GEMM remain unverified. In particular, wave64 does not halve the per-lane A/B
fragment registers, and physical register arithmetic must include64 lanes.

The proposed investigation redistributes a fixed expert output tile across
more threads; it must account for cooperative payload loading, duplicated WMMA
operands, epilogue layout and workgroup limits before any timing. It is not a
wave-width flag change to the production kernel.

[AMD's WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) documents the two
wave modes and fragment sizes. The retained exact source, command, exit status
and assembly hash make this local capability check independently inspectable.
The immutable object/assembly remain in
`~/.cache/ds41-runs/wave64-builtin-capability-v1`.
