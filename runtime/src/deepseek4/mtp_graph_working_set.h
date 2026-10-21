#pragma once
#include "dspark_graph_sizing.h"
#include "ggml-backend.h"
#include <array>
#include <cstddef>
#include <optional>
namespace luce::common {
class PreparedDSparkDescriptors;
struct MtpRetainedGraphOwner {
    size_t arena_bytes = 0;
    size_t metadata_bytes = 0;
    size_t pinned_stage_bytes = 0;
    GraphKernelScratchEstimate kernel_scratch = absent_graph_kernel_scratch();
    size_t charged_bytes = 0; // Sum page-rounded physical owners, not one rounded subtotal.
};
struct MtpGraphWorkingSetRequest {
    int window_rows = 0;
    bool projected_context = false;
};
struct MtpGraphWorkingSet {
    MtpRetainedGraphOwner draft;
    std::array<MtpRetainedGraphOwner, DSparkContextProjectionGraphSlots> projections{};
    size_t projection_stage_bytes = 0; // ONE shared transport, not eight copies.
    MtpRetainedGraphOwner greedy_head;
    MtpRetainedGraphOwner fallback_head;
    MtpRetainedGraphOwner hidden_logits; // Ephemeral graph, not a retained allocator.
    size_t hidden_logits_host_bytes = 0;
    size_t fallback_candidate_hidden_bytes = 0;
    size_t draft_host_padding_bytes = 0;
    size_t draft_host_mask_bytes = 0;
    size_t draft_host_scale_bytes = 0; // ONE of two fixed per-layer HC scalar vectors.
    size_t draft_host_cache_bytes =
        0; // Exact fixed vector payload capacity; allocator headers excluded.
    size_t projection_position_bytes = 0; // One ephemeral position vector, not one per cache slot.
    size_t transient_host_capacity_bytes = 0; // Fallback candidate/logit vector capacity.
    size_t transient_peak_bytes = 0;
    size_t retained_bytes = 0;
    size_t total_bytes =
        0; // Named normal-serving owners, not a complete bank/host admission bound.
    // Evaluation memos retire at the next graph compute, unlike graph arenas.
    // Complete branches use the serialized maxima, never sum all cache slots.
    GraphKernelScratchEstimate kernel_scratch = absent_graph_kernel_scratch();
    std::optional<size_t> total_with_kernel_scratch;
    size_t projection_shapes = 0;
    size_t draft_shapes = 0;
    size_t head_shapes = 0;
};
// Serialized normal unsplit, fixed projected-context DSpark session; no overlap probe, split head,
// diagnostic taps or dormant tree/top-K head API. Each cache retains its own
// maximum, even when the current request uses another output mode. The caller
// supplies the validated trailing feature window and actual buffer-type rules.
// Immutable weights, projected windows, admitted request scratch and kernel
// pools are NOT included. Host-vector allocator headers/usable-size padding and
// small graph-allocator/control-object overhead require physical-consumer accounting.
MtpGraphWorkingSet size_mtp_graph_working_set(const PreparedDSparkDescriptors &,
                                              ggml_tensor *target_output,
                                              ggml_backend_buffer_type_t,
                                              const MtpGraphWorkingSetRequest &);
} // namespace luce::common
