#pragma once
#include "deepseek4_prefill_sizing.h"
#include "deepseek4_paged_target_features.h"
#include <vector>
#include <string>
#include <limits>
#include <stdexcept>

namespace luce::common {
struct DeepSeek4PrefillOwnerRequest {
    int max_context = 0, prefix_tokens = 0, checkpoint = 0;
    int maximum_chunk_rows = 8192;
    // Optional operating horizon for phase scratch and, when bounded_cache is
    // set, temporary cache storage. Admit growth before a larger prefix.
    int history_ceiling = 0;
    // Independent of the canonical paged pool capacity, a temporary
    // chronological stager may allocate only its admitted operating horizon.
    bool bounded_cache = false;
    bool decoders_present = false;
    bool retain_diagnostics = true;
    std::optional<luce::deepseek4::GraphBackendCapabilities> backend_capabilities;
    std::optional<DeepSeek4PagedTargetCapturePlan> capture;
    bool images = false; // envelope capability, or the concrete schedule's image phase
    // Envelope phase ownership only. VL descriptors and the complete kernel
    // union stay bound even when an actual text phase needs smaller arenas.
    bool include_image_topologies = true;
    bool profiled_experts = false;
    // Concrete interval: prefix_tokens remains the ACTUAL quantum cone/capture
    // endpoint used by the resumable producer. True prompt length is identity
    // only; substituting it into the cone would prune resume feature tails.
    // End must be an actual producer chunk boundary.
    int first_token = 0, end_token = 0;
    int true_prompt_tokens = 0;
    size_t allocator_max_chunk_bytes = 0;

};
struct DeepSeek4PrefillOwnerInterval {
    int chunk_first = 0, chunk_rows = 0, layer = 0;
    int first = 0, rows = 0;
    bool kv_only = false;
    DeepSeek4PrefillArenaEstimate phases;
};
struct DeepSeek4PrefillChunkOwners {
    int first = 0, rows = 0;
    size_t native_transport_bytes = 0, pinned_transport_bytes = 0;
    size_t pinned_tensor_metadata_bytes = 0;
    size_t engram_keys_bytes = 0, engram_read_scratch_bytes = 0;
    size_t engram_reader_stack_bytes = 0;
    size_t shared_attention_ffn_bytes = 0, retained_ffn_bytes = 0;
    size_t hc_pre_bytes = 0, hc_post_bytes = 0, engram_apply_bytes = 0;
    size_t phase_native_bytes = 0, phase_metadata_bytes = 0;
    size_t phase_all_temporaries_bound = 0, attention_host_staging_bytes = 0;
};
// A checked concrete stager schedule, NOT a universal envelope for every
// possible prefix/checkpoint/decoder schedule at max_context. All bytes derive
// from producer tensor/layout helpers and the defined interval topologies.
struct DeepSeek4PrefillOwnerPlan {
    size_t cache_native_bytes = 0, cache_metadata_bytes = 0;
    size_t selection_native_bytes = 0, selection_metadata_bytes = 0;
    size_t prompt_tokens_bytes = 0;
    size_t feature_window_bytes = 0, feature_hc_scratch_bytes = 0;
    // Shared per model/backend, not a duplicate charge for each stager/cache.
    size_t shared_hc_native_bytes = 0, shared_hc_metadata_bytes = 0;
    size_t shared_hc_host_bytes = 0;
    size_t cache_hash_host_bytes = 0;
    // Conservative sums of maximum simultaneously retained owner classes;
    // not measurements of an executed high-water mark.
    size_t peak_stager_native_bytes = 0, peak_stager_host_bytes = 0;
    size_t peak_stager_metadata_bytes = 0;
    size_t peak_native_all_temporaries_bound = 0;
    size_t peak_shared_phase_arena_bytes = 0;
    GraphKernelScratchEstimate kernel_scratch = absent_graph_kernel_scratch();
    bool concrete_interval = false;
    DeepSeek4PrefillOwnerRequest interval_identity;
    size_t allocator_alignment = 0;

    // Production begins with a fence/peer-arena retirement. Active request,
    // draft, feature/KV and target/MTP caches rebuilt between yields still
    // coexist; caller must combine their separately derived owner plans.
    bool requires_reproducible_peer_retirement = true;
    bool external_active_execution_overlap = true;
    bool attention_host_staging_is_pageable = true;
    std::vector<DeepSeek4PrefillChunkOwners> chunks;
    std::vector<DeepSeek4PrefillOwnerInterval> intervals;
};
DeepSeek4PrefillOwnerPlan deepseek4_size_prefill_owners(
    const DeepSeek4Weights &, ggml_backend_buffer_type_t,
    const DeepSeek4PrefillOwnerRequest &);

// Exact schedule receipt, never a universal history/row envelope. Unsupported
// endpoints/policies throw; callers retain broad-envelope admission as fallback.
// Phase topology identities must be checked against actual graph definitions
// BEFORE allocation; this receipt alone grants no execution/bank authority.
DeepSeek4PrefillOwnerPlan deepseek4_size_prefill_interval(
    const DeepSeek4Weights &, ggml_backend_buffer_type_t,
    const DeepSeek4PrefillOwnerRequest &);
size_t deepseek4_serial_prefill_arena_chunk_bytes();

// Finite chronological cold-prefill families for chunk ceilings 2048/3072/4096/8192
// and the two-slot image 1280 fallback;
// separate from a concrete schedule. This is not the complete execution bank (active requests, MTP,
// paged KV and shared HC owners remain separately admitted).
// All other member metadata remains additive. Only the explicitly retired
// serial-attention mapping can be shared across member invocations.
inline size_t prefill_cohort_member_metadata_bytes(size_t member_metadata,
        size_t serial_attention_metadata, size_t members) {
    if(members<1 || members>4 || serial_attention_metadata>member_metadata)
        throw std::invalid_argument("invalid cohort metadata lifetime split");
    if(member_metadata>std::numeric_limits<size_t>::max()/members)
        throw std::overflow_error("cohort metadata multiplication");
    return member_metadata*members-serial_attention_metadata*(members-1);
}
struct DeepSeek4PrefillOwnerEnvelope {
    int maximum_context = 0, maximum_chunk_rows = 0;
    size_t topology_cases = 0;
    size_t cache_and_selection_bytes = 0, native_transport_bytes = 0;
    size_t shared_attention_ffn_bytes = 0, retained_small_ffn_bytes = 0;
    size_t attention_only_bytes = 0, ordinary_ffn_bytes = 0, engram_only_bytes = 0;
    size_t attention_arena_bytes = 0, ordinary_ffn_arena_bytes = 0;
    size_t hc_pre_bytes = 0, hc_post_bytes = 0, engram_apply_bytes = 0;
    size_t native_bytes = 0, host_bytes = 0, metadata_bytes = 0;
    // Included in metadata_bytes; actual attention-context reservation maximum.
    size_t member_serial_attention_metadata = 0;
    // Shared model mirrors: report separately, admit once across executors.
    size_t shared_hc_native_bytes = 0, shared_hc_host_bytes = 0;
    size_t shared_hc_metadata_bytes = 0;
    GraphKernelScratchEstimate kernel_scratch = absent_graph_kernel_scratch();
};
DeepSeek4PrefillOwnerEnvelope deepseek4_size_prefill_owner_envelope(
    const DeepSeek4Weights &, ggml_backend_buffer_type_t,
    const DeepSeek4PrefillOwnerRequest &);
// Diagnostic ownership only: no runtime coordinator or startup admission.
// One physical stager permit, four private bounded histories. Configured paged
// capacity remains unchanged; larger fresh prefixes use the ordinary stager.
struct DeepSeek4PrefillCohortOwnerRequest {
    int configured_context = 401408, history_ceiling = 131072;
    int members = 4, member_rows = 512;
    // Metadata diagnostic only; always returns incomplete and cannot admit execution.
    bool diagnostic_endpoints_only = false;
    bool profiled_experts = false;
    std::optional<luce::deepseek4::GraphBackendCapabilities> backend_capabilities;
};
struct DeepSeek4PrefillCohortOwnerEnvelope {
    bool complete = false;
    std::string reason;
    int configured_context = 0, history_ceiling = 0, total_rows = 0;
    size_t histories_and_selections = 0, member_transport = 0;
    size_t retained_collapsed_and_split = 0;
    size_t member_control_bytes = 0, coordinator_control_bytes = 0;
    size_t serial_attention = 0, packed_ffn = 0, shared_phase = 0;
    size_t serial_attention_arena = 0, ordinary_ffn_arena = 0, engram_phase_bound = 0;
    size_t canonical_phase_arena_bytes = 0;
    size_t packed_ffn_arena = 0, packed_ffn_nodes = 0;
    size_t packed_metadata_classes = 0, packed_topology_cases = 0;
    size_t member_serial_attention_metadata = 0, retired_attention_metadata_credit = 0;
    size_t native_bytes = 0, host_bytes = 0, metadata_bytes = 0;
    size_t shared_hc_native_bytes = 0, shared_hc_host_bytes = 0;
    size_t shared_hc_metadata_bytes = 0;
    GraphKernelScratchEstimate kernel_scratch = absent_graph_kernel_scratch();
    // This peak requires every attention invocation fenced before reusing its
    // arena, and every member HC-post finished before packed-FFN arena reuse.
    bool requires_fenced_phase_reuse = true;
};
struct DeepSeek4PackedPrefillPhaseEstimate : DeepSeek4PrefillPhaseEstimate {
    size_t metadata_classes = 0, topology_cases = 0;
};
DeepSeek4PackedPrefillPhaseEstimate deepseek4_size_packed_prefill_ffn(
    const DeepSeek4Weights &, ggml_backend_buffer_type_t, int maximum_member_rows = 512, bool diagnostic_endpoints_only = false,
    bool profiled_experts = false);
DeepSeek4PrefillCohortOwnerEnvelope deepseek4_size_prefill_cohort_owners(
    const DeepSeek4Weights &, ggml_backend_buffer_type_t,
    const DeepSeek4PrefillCohortOwnerRequest &);
} // namespace luce::common
