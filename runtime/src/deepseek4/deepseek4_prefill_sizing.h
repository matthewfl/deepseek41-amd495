#pragma once
#include "common/graph_kernel_scratch.h"
#include "graph_backend_capabilities.h"
#include "ggml-backend.h"
#include <cstddef>
#include <optional>
#include <array>
#include <cstdint>
#include <vector>

namespace luce::common {
struct DeepSeek4Weights;
struct DeepSeek4Cache;
struct DeepSeek4PrefillSizingInputs {
    std::optional<luce::deepseek4::GraphBackendCapabilities> backend_capabilities;
    bool adaptive = false;
    bool profiled_experts = false;
    bool hash_routing_loaded = false;
    bool kv_only = false;
    int selection_first = 0;
    int selection_columns = 0;
    bool images = false;
    size_t allocator_max_chunk_bytes = 0; // Zero preserves legacy metadata policy.
    bool record_topology_identity = false;
};
struct DeepSeek4PrefillTopologyVariant {
    int first = 0, count = 0;
    std::array<uint8_t,32> identity{};
};
struct DeepSeek4PrefillPhaseEstimate {
    GraphKernelScratchEstimate kernel_scratch = absent_graph_kernel_scratch();
    size_t arena_bytes = 0;
    std::array<uint8_t,32> topology_identity{};
    bool topology_identity_complete = false;
    std::vector<DeepSeek4PrefillTopologyVariant> topology_variants;
    size_t metadata_bytes = 0;
    size_t metadata_used_bytes = 0;
    size_t graph_nodes = 0;
    // Conservative for this defined topology: all non-view, non-external
    // temporary tensors, independently aligned to the backend buffer type.
    size_t all_temporaries_bytes = 0;
    // Host input staging retained alongside graph arena during execution.
    size_t host_input_bytes = 0;
};
struct DeepSeek4PrefillArenaEstimate {
    DeepSeek4PrefillPhaseEstimate attention, ffn, hc_pre, hc_post, engram;
    // Attention and FFN share one producer arena only when the actual serial
    // prefill policy permits it. Qualified Engram apply can borrow that same
    // arena; HC phases retain distinct owners.
    bool attention_ffn_share_arena = false;
    bool engram_share_arena = false;
    bool hc_pre_borrowed = false, hc_post_borrowed = false, hc_post_inplace = false;
    bool ffn_retained_per_layer = false;
    size_t reusable_attention_ffn_bytes = 0;
};
// Exact defined DAG identity. External ownership is explicit for metadata
// descriptors; runtime callers supply the corresponding admitted bindings.
std::array<uint8_t,32> deepseek4_prefill_topology_identity(
    ggml_cgraph *, ggml_backend_buffer_type_t, size_t allocator_max_chunk_bytes,
    const std::vector<ggml_tensor *> &external);

// Normal adaptive, dense-flash, single-layer cold-prefill band (6..8192 rows).
// Cache descriptors include the actual pre-band compressed counts/swa_floor.
// No checkpoint payload, backend allocation, upload or execution occurs.
// Reports phase owners, not a complete bank capacity. Model/cache/selection,
// residual transport and journals are external and must be admitted separately.
DeepSeek4PrefillArenaEstimate deepseek4_size_prefill_layer(
    const DeepSeek4Weights &, DeepSeek4Cache &, int layer, int position, int tokens,
    ggml_backend_buffer_type_t, const DeepSeek4PrefillSizingInputs &);
} // namespace luce::common
