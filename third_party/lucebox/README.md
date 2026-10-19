# Packed expert GEMM reference

`mix-wmma-moe.cu` is an unmodified snapshot from Lucebox commit5da14bb, path
`server/deps/llama.cpp/ggml/src/ggml-cuda/mix-wmma-moe.cu`.
Origin: https://github.com/Luce-Org/lucebox (local reviewed checkout is authoritative).
The source's ggml subtree carries the MIT license; the containing Lucebox project
carries Apache2.0. Both are preserved under `third_party/licenses`.

The experimental `src/hip/routed_wmma.hip` adapts the gfx11 wave/fragment and
expert-route tiling design for native BF16 compute, independent expert pointers,
native FP4 or uniform signed FP2S storage, and BF16 output. It does not include
the ggml host, registry, learned-codebook or F16 activation machinery.

`rocmfp2_mix.cu` is a second unmodified snapshot from the same checkout/revision,
with its own SHA/provenance file. `src/hip/routed_gemv.hip` adapts its block-strided
flat-fold matvec and fused gate/up design. The new operator retains native
BF16/FP8 activation quantization and BF16 projection rounding, accepts immutable
per-expert pointer tables and supports both native FP4 and uniform FP2S. The
original learned-codebook/registry/ggml host machinery is not imported into the
operator. Numerical equivalence to the source runtime is not implied: component
comparisons target this runtime's existing native/compact adapters.
