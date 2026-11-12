#pragma once
#include "common/graph_kernel_scratch.h"
#include "ggml-backend.h"
#include <cstddef>
#include <cstdint>
#include <string>
namespace luce::common {
class PreparedModelDescriptors;
// Normal adaptive paged q1..5 target verification and up to four-sequence decode.
// Ratios 0/1/2; owner sizes derive from the actual slot/context geometry.
// The current libstdc++16/glibc2.44 host-capacity profile is retained.
// Unsupported estimates have mandatory_bytes=0.
// Cache graphs beyond the active evaluation are pressure-evictable and excluded.
// Snapshot/journal storage, canonical KV, session scratch and shared HC mirrors
// are owned/admitted separately, never charged again here.
struct PagedVerifierWorkingSet {
    bool supported = false;
    std::string reason;
    size_t topology_families = 0;
    size_t graph_temporaries = 0, metadata = 0;
    size_t upload = 0, upload_replacement_overlap = 0;
    size_t local_history_capacity = 0, control_capacity = 0;
    size_t malloc_allocation_count = 0, malloc_rounding = 0;
    GraphKernelScratchEstimate kernel_scratch = absent_graph_kernel_scratch();
    size_t mandatory_bytes = 0;
    // Inventory only; never added to mandatory_bytes.
    size_t optional_upload_cache = 0;
};
PagedVerifierWorkingSet size_paged_verifier_working_set(PreparedModelDescriptors &,
                                                       ggml_backend_buffer_type_t);
PagedVerifierWorkingSet size_paged_verifier_working_set(PreparedModelDescriptors &,
                                                       ggml_backend_buffer_type_t,
                                                       bool preserve_concurrent_captures,
                                                       uint32_t history_ceiling = 0);
} // namespace luce::common
