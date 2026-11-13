#pragma once
#include "common/graph_kernel_scratch.h"
#include "deepseek4_paged_cache.h"
#include "ggml-backend.h"
#include "graph_backend_capabilities.h"
#include <cstddef>
#include <optional>
#include <vector>
namespace luce::common {
struct DeepSeek4Weights;
struct DeepSeek4PagedCache;
struct DeepSeek4PagedPrefixSnapshots;
struct DeepSeek4PagedCohortGraphInputs;
// Non-executing geometry facts normally supplied by materialized runtime
// owners. No payload pointer or checkpoint byte is read by the sizing call.
struct DeepSeek4VerificationSizingInputs {
    std::optional<luce::deepseek4::GraphBackendCapabilities> backend_capabilities;
    bool adaptive = false;
    // Startup reserves the union of ordinary and profile-banked FFN graphs.
    bool profiled_experts = false;
    bool have_token_ids = true;
    bool bucket_history = true;
    // Explicit producer policy; unset follows the execution environment.
    std::optional<bool> mapped_buckets;
    size_t engram_key_floats = 0;
    std::vector<int> engram_layer_ids;
    std::vector<bool> hash_routing_loaded;
    std::vector<int> capture_layers;
    const DeepSeek4PagedPrefixSnapshots *prefix_snapshots = nullptr;
    const DeepSeek4PagedCohortGraphInputs *cohort = nullptr;
};
struct DeepSeek4VerificationArenaEstimate {
    GraphKernelScratchEstimate kernel_scratch;
    size_t arena_bytes = 0;
    size_t all_temporaries_bytes = 0; // Independently aligned non-view, non-external tensors.
    size_t upload_keys = 0, upload_i32 = 0, upload_i64 = 0, upload_gather = 0;
    size_t metadata_bytes = 0; // Reserved backing, not merely used tensor metadata.
    size_t metadata_used_bytes = 0;
    size_t graph_nodes = 0;
    size_t adaptive_ffn_nodes = 0;
};
// Weights/cache may consist entirely of no_alloc tensors. Input contexts must
// contain only externally owned model/cache descriptors, never graph scratch.
// Qualified profile: F32 raw/F16 compressed paged attention. Optional legacy
// F16-raw verification is rejected. Result covers graph arena only, not a
// complete execution-bank minimum.
DeepSeek4VerificationArenaEstimate
deepseek4_size_paged_verification(const DeepSeek4Weights &, DeepSeek4PagedCache &,
                                  const std::vector<std::vector<DeepSeek4GatheredLaneRows>> &,
                                  ggml_backend_buffer_type_t,
                                  const DeepSeek4VerificationSizingInputs &);
} // namespace luce::common
