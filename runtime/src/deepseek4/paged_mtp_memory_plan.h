#pragma once
#include "dspark_context_geometry.h"
#include "dspark_host_scratch.h"
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-layout.h"
#include "common/paged_attention_config.h"
#include <stdexcept>

namespace luce::deepseek4 {
// Typed producer contract, not configuration knobs. The artifact allocator
// supplies its full immutable weight charge from tensor metadata. Execution
// and target-adapter planners supply their bounded serialized owner sizes.
struct PagedMtpMemoryGeometry {
    uint32_t slots = 0;
    uint64_t capture_layers = 0, embedding = 0, verify_rows = 0, target_hc = 0;
    uint64_t draft_block = 0, vocabulary = 0, max_context = 0;
    luce::common::DSparkContextGeometry projected;
    uint64_t shared_weight_bytes = 0;
    uint64_t shared_round_scratch_bytes = 0;   // Includes <=5 current verify feature rows.
    uint64_t shared_target_rollback_bytes = 0; // Adapter's touched rows/state, not full KV.
};
struct PagedMtpMemoryPlan {
    uint64_t shared_weights = 0;
    uint64_t slot_features = 0, slot_projected_context = 0, slot_host_context = 0,
             slot_persistent = 0, slot_request_scratch = 0, slot_sampling_metadata = 0;
    uint64_t all_slots = 0, shared_round = 0, shared_rollback = 0;
    uint64_t prefix_features = 0, shared_cold_capture = 0;
    uint64_t workspace_bytes = 0, total_bytes = 0;
};
inline uint64_t mtp_geometry_add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a)
        throw std::overflow_error("paged MTP admission overflow");
    return a + b;
}
inline uint64_t mtp_geometry_mul(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a)
        throw std::overflow_error("paged MTP admission overflow");
    return a * b;
}
inline uint64_t mtp_geometry_pages(uint64_t n) { return mtp_geometry_add(n, 4095) / 4096 * 4096; }
inline PagedMtpMemoryPlan plan_paged_mtp_memory(const PagedMtpMemoryGeometry &g) {
    if (!g.slots || g.slots > luce::common::DEEPSEEK4_MAX_PAGED_SEQUENCES || !g.capture_layers ||
        !g.embedding || !g.draft_block || !g.vocabulary || !g.max_context || !g.target_hc || !g.verify_rows || g.verify_rows > DS41_SAMPLE_MAX_ROWS ||
        !g.shared_weight_bytes || !g.shared_round_scratch_bytes || !g.shared_target_rollback_bytes)
        throw std::invalid_argument("incomplete paged MTP ownership geometry");
    PagedMtpMemoryPlan p;
    p.shared_weights = mtp_geometry_pages(g.shared_weight_bytes);
    const uint64_t feature_row =
        mtp_geometry_mul(mtp_geometry_mul(g.capture_layers, g.embedding), sizeof(float));
    p.slot_features = mtp_geometry_pages(mtp_geometry_mul(feature_row, g.projected.window));
    p.slot_projected_context =
        mtp_geometry_pages(luce::common::dspark_projected_context_bytes(g.projected));
    p.slot_host_context = mtp_geometry_pages(luce::common::dspark_context_host_bytes(g.projected));
    p.slot_request_scratch = mtp_geometry_pages(luce::common::DSparkHostScratchGeometry{
        size_t(g.embedding), size_t(g.draft_block), size_t(g.capture_layers), size_t(g.vocabulary)}.bytes());
    // Sampling has at most five simultaneous rows plus the persistent request
    // history. Reserve its control storage even for requests that stay greedy.
    p.slot_sampling_metadata = mtp_geometry_pages(mtp_geometry_add(
        mtp_geometry_mul(mtp_geometry_mul(g.verify_rows, g.vocabulary), sizeof(std::pair<float, int>)),
        mtp_geometry_mul(mtp_geometry_mul(g.verify_rows + 1, mtp_geometry_add(g.max_context, 5)), sizeof(int32_t))));
    p.slot_persistent = mtp_geometry_add(
        p.slot_features, mtp_geometry_add(p.slot_projected_context,
            mtp_geometry_add(p.slot_host_context, mtp_geometry_add(p.slot_request_scratch, p.slot_sampling_metadata))));
    if (g.shared_round_scratch_bytes < mtp_geometry_mul(feature_row, g.verify_rows))
        throw std::invalid_argument("shared round does not cover captured verify rows");
    p.all_slots = mtp_geometry_mul(p.slot_persistent, g.slots);
    p.shared_round = mtp_geometry_pages(g.shared_round_scratch_bytes);
    p.shared_rollback = mtp_geometry_pages(g.shared_target_rollback_bytes);
    const uint64_t prefix_owners = luce::common::DEEPSEEK4_MAX_PREFIX_CHECKPOINTS + g.slots;
    p.prefix_features = mtp_geometry_mul(prefix_owners, p.slot_features);
    p.shared_cold_capture = mtp_geometry_pages(mtp_geometry_mul(
        mtp_geometry_mul(mtp_geometry_mul(g.embedding, g.target_hc), g.projected.window),
        sizeof(float)));
    p.workspace_bytes =
        mtp_geometry_add(mtp_geometry_add(p.all_slots, p.prefix_features),
                         mtp_geometry_add(p.shared_cold_capture,
                                          mtp_geometry_add(p.shared_round, p.shared_rollback)));
    p.total_bytes = mtp_geometry_add(p.shared_weights, p.workspace_bytes);
    if (p.total_bytes > SIZE_MAX)
        throw std::overflow_error("paged MTP host address size overflow");
    return p;
}
} // namespace luce::deepseek4
