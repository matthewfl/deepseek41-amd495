#pragma once

#include "ggml-backend.h"
#include <cstddef>
#include <string>

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
#include "ggml-cuda-workspace.h"
#endif

namespace luce::common {

// Physical pool charges outside the graph arena. Incomplete estimates are
// diagnostic only and must never be consumed as an execution allowance.
struct GraphKernelScratchEstimate {
    bool complete = false;
    size_t transient_charge = 0;
    size_t retained_charge = 0;
    size_t total_charge = 0;
    size_t largest_request = 0;
    size_t unsupported_nodes = 0;
    int first_unsupported_node = -1;
    std::string reason = "kernel scratch sizing requires the qualified HIP backend";
};

// Reads graph metadata only; does not allocate payload or execute the graph.
// Retained charges include evaluation memos that outlive individual nodes;
// total_charge is retained_charge plus the largest transient node overlap.
inline GraphKernelScratchEstimate size_graph_kernel_scratch(
        ggml_backend_buffer_type_t buffer_type, ggml_cgraph *graph) {
    GraphKernelScratchEstimate result;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    ggml_cuda_graph_pool_estimate native;
    ggml_backend_cuda_size_graph_pool(buffer_type, graph, &native);
    result.complete = native.complete;
    result.transient_charge = native.transient_charge;
    result.retained_charge = native.retained_charge;
    result.total_charge = native.total_charge;
    result.largest_request = native.largest_request;
    result.unsupported_nodes = native.unsupported_nodes;
    result.first_unsupported_node = native.first_unsupported_node;
    result.reason = native.reason ? native.reason : "";
#else
    (void)buffer_type;
    (void)graph;
#endif
    return result;
}

// An omitted phase has no graph and therefore no pool owner. This differs
// from an unqualified backend or an unsupported graph, which is incomplete.
inline GraphKernelScratchEstimate absent_graph_kernel_scratch() {
    GraphKernelScratchEstimate result;
    result.complete = true;
    result.reason.clear();
    return result;
}

} // namespace luce::common
