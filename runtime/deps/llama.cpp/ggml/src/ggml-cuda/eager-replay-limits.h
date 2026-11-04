#pragma once
#include <cstddef>
// Topology metadata and executable HIP nodes are different resources. A view
// contributes to the former but launches no kernel. Every executable still
// shares the same fixed aggregate driver reservation and node budget.
inline constexpr size_t ggml_cuda_eager_max_topology_nodes=32768;
inline constexpr size_t ggml_cuda_eager_max_total_hip_nodes=32768;
inline constexpr size_t ggml_cuda_eager_max_signature_bytes=size_t(8)<<20;
inline constexpr size_t ggml_cuda_eager_opaque_admission_bytes=size_t(256)<<20;
inline constexpr bool ggml_cuda_eager_topology_nodes_supported(size_t nodes) {
    return nodes>=1 && nodes<=ggml_cuda_eager_max_topology_nodes;
}
inline constexpr bool ggml_cuda_eager_captured_nodes_fit(size_t nodes,size_t other) {
    return other<=ggml_cuda_eager_max_total_hip_nodes &&
        nodes<=ggml_cuda_eager_max_total_hip_nodes-other;
}
