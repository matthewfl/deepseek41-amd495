# Q_B workgroup-order locality hypothesis

The frozen compiler-generated Q_B kernel traverses 256 weight tiles before
reusing a weight tile at the next query tile. The weight matrix is 83,886,080
bytes, larger than the GPU agent’s reported 32 MiB L3. The retained ATT shows
large packet-readiness waits despite substantial in-wave prefetch lead. These
are a reason to test request locality, not proof of cache misses or saturation.

The candidate changes only workgroup-ID mapping: query tiles advance first,
so the same weight tile serves 16 query tiles consecutively. The
[tile proof](tile-proof.json) verifies a bijection over every original output
tile. At a descriptive 80-workgroup window, source operand footprint falls
from a maximum 26.87 MB to 7.21 MB. This window is not a measured dispatch
schedule or a cache simulation; it excludes output/cache policy and K-stage
timing. No physical traffic or latency reduction is inferred from it.

The installed transpose flag is a verified no-op for this flattened kernel.
A late-IR paired control instead recompiles unchanged and ID-remapped IR with
the same available backend. It must preserve tensor arithmetic, BF16 output
rounding, three-pointer ABI and all original numerical thresholds. Compiler
compatibility edits must be identical in the pair, documented and checked
against the original compiler-produced reference; they cannot be attributed
to the workgroup-order change. The subsequent [paired measurement](../iree-qb-late-raster/README.md) achieved
1.320x within-pair, with all outputs bit-exact, but remains slower than rocBLAS.

For buffer-resource API compatibility, the three positive byte extents are
5,242,880, 83,886,080 and 134,217,728, all below 2^31. Widening them to the older
i64 API preserves the gfx1151 32-bit descriptor extent field; stride and flags
stay unchanged. See [LLVM 23 AMDGPU documentation](https://releases.llvm.org/23.1.0/docs/AMDGPUUsage.html)
and [current intrinsic semantics](https://llvm.org/docs/AMDGPUUsage.html).
Actual descriptor words and numerical outputs still require verification.
