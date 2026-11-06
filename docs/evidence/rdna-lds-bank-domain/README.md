# RDNA LDS bank domain: primary-source clarification

Source lookup only, 2026-11-06; no build or GPU work.

AMD's [RDNA3 ISA guide, chapter12](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content) describes128KiB/WGP,64 DWORD banks, split into two32-bank sets affiliated with the two SIMD pairs. Each bank has separate read/write ports. This confirms that64 physical banks/WGP does not imply64 independent banks available to one SIMD instruction. It does not specify the exact b128 or two-address lane-service phases needed by our layout proof.

AMD's [GEMM optimization guide](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/docs-1.0.0/patterns/examples/matrix-multiply-optimization.html), bank table and following note, explicitly includes RDNA3.5 and explains that a wave accesses its affiliated32-bank set; WGP mode spans both sets. Therefore the existing32-bank enumeration remains relevant. Treating a flat64-bank modulo mapping as the sole per-wave model would be unsupported.

This narrows the uncertainty; it does not prove our padding-free XOR layout has equal instruction latency. Exact service phases, broadcast and concurrent waves still require target-specific evidence. Its207-register compile failure independently closes that candidate. No layout is reopened by this documentation correction.
