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
