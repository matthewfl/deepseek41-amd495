#include "mtp_graph_working_set.h"
#include "mtp_kernel_scratch_accumulator.h"
#include "prepared_dspark_descriptors.h"
#include "dspark_head_bindings.h"
#include "common/dspark_head_sizing.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>

namespace luce::common {
namespace {
size_t add(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b)
        throw std::overflow_error("MTP graph working set sum");
    return a + b;
}
size_t multiply(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::overflow_error("MTP graph working set product");
    return a * b;
}
size_t charge(size_t bytes) {
    if (!bytes)
        return 0;
    return add(bytes, 4095) / 4096 * 4096;
}
void retain_scratch(MtpGraphWorkingSet &result, MtpRetainedGraphOwner &owner,
                    const GraphKernelScratchEstimate &scratch, const char *phase) {
    merge_mtp_evaluation_scratch(owner.kernel_scratch, scratch, phase);
    merge_mtp_evaluation_scratch(result.kernel_scratch, scratch, phase);
}
void retain(MtpRetainedGraphOwner &owner, size_t arena, size_t metadata, size_t stage = 0) {
    owner.arena_bytes = std::max(owner.arena_bytes, arena);
    owner.metadata_bytes = std::max(owner.metadata_bytes, metadata);
    owner.pinned_stage_bytes = std::max(owner.pinned_stage_bytes, stage);
    owner.charged_bytes = add(add(charge(owner.arena_bytes), charge(owner.metadata_bytes)),
                              charge(owner.pinned_stage_bytes));
}
} // namespace
MtpGraphWorkingSet size_mtp_graph_working_set(const PreparedDSparkDescriptors &prepared,
                                              ggml_tensor *target_output,
                                              ggml_backend_buffer_type_t buffer_type,
                                              const MtpGraphWorkingSetRequest &request) {
    const auto &d = prepared.drafter();
    if (!request.projected_context || !buffer_type || !target_output || request.window_rows < 1 ||
        request.window_rows > d.core.n_swa || d.core.n_swa > 4096 || d.block_size < 2 ||
        d.block_size > 5 || d.split_size != 1 || d.cluster_rt)
        throw std::invalid_argument("unsupported normal MTP graph sizing profile");
    const auto shim = make_dspark_shim(d);
    MtpGraphWorkingSet result;
    const auto draft_shape = [&](int rows) {
        const auto estimate =
            deepseek4_size_dspark_draft_graph(d, rows, request.projected_context, buffer_type);
        retain(result.draft, estimate.arena_bytes, estimate.metadata_bytes,
               estimate.transport_bytes);
        retain_scratch(result, result.draft, estimate.kernel_scratch, "draft");
        ++result.draft_shapes;
    };
    // The normal projected policy fixes the draft graph at n_swa even before
    // its valid history fills. All first-load/append projection widths remain
    // reachable, and cache slots 1..7 do not replace the larger-shape slot 0.
    draft_shape(d.core.n_swa);
    for (int columns = 1; columns <= request.window_rows; ++columns) {
        const auto estimate = deepseek4_size_dspark_context_projection(d, columns, buffer_type);
        auto &slot = result.projections.at(estimate.cache_slot);
        retain(slot, estimate.arena_bytes, estimate.metadata_bytes);
        result.projection_stage_bytes =
            std::max(result.projection_stage_bytes, estimate.transport_bytes);
        retain_scratch(result, slot, estimate.kernel_scratch, "context projection");
        ++result.projection_shapes;
    }
    const bool have_confidence = d.confidence_w && d.confidence_b && d.confidence_dim > 0;
    const int candidates = d.block_size - 1;
    // Both opt-in shortlist sizes share the existing greedy graph owner.
    // Size a leaf descriptor only: immutable packed model storage is owned
    // and reserved by the target loader, never duplicated here.
    auto *packed_ctx = ggml_init({ggml_tensor_overhead()*2 + 4096, nullptr, true});
    if (!packed_ctx) throw std::bad_alloc();
    const auto packed_cleanup = std::unique_ptr<ggml_context, decltype(&ggml_free)>(packed_ctx, ggml_free);
    auto *packed = target_output->type == GGML_TYPE_BF16 && target_output->ne[0] == 5120 &&
        ggml_is_contiguous(target_output) && target_output->ne[1] >= 4096
        ? ggml_new_tensor_1d(packed_ctx, GGML_TYPE_I32, 161*target_output->ne[1]) : nullptr;
    for (int count = 1; count <= candidates; ++count) {
        for (int confidence = 0; confidence <= int(have_confidence); ++confidence) {
            // Margin is not requested by DSparkSerialSession. Confidence width
            // may be enabled by the ordinary width policy, so retain both modes.
            const auto greedy = dspark_size_head_graph(shim, target_output, count,
                                                       DSparkHeadGraphMode::greedy_chain,
                                                       confidence != 0, false, buffer_type);
            retain(result.greedy_head, greedy.arena_bytes, greedy.metadata_bytes,
                   greedy.pinned_stage_bytes);
            retain_scratch(result, result.greedy_head, greedy.kernel_scratch, "greedy head");
            ++result.head_shapes;
        }
        if (packed) for (int confidence = 0; confidence <= int(have_confidence); ++confidence)
          for (int shortlist : {1024, 4096}) {
            const auto estimate = dspark_size_head_graph(shim, target_output, count,
                DSparkHeadGraphMode::greedy_chain, confidence != 0, false, buffer_type, packed, shortlist);
            retain(result.greedy_head, estimate.arena_bytes, estimate.metadata_bytes, estimate.pinned_stage_bytes);
            retain_scratch(result, result.greedy_head, estimate.kernel_scratch, "greedy shortlist head");
            ++result.head_shapes;
        }
        const auto hidden = dspark_size_hidden_logits_graph(target_output, count, buffer_type);
        retain(result.hidden_logits, hidden.arena_bytes, hidden.metadata_bytes);
        retain_scratch(result, result.hidden_logits, hidden.kernel_scratch, "hidden logits");
        result.hidden_logits_host_bytes =
            std::max(result.hidden_logits_host_bytes, hidden.host_logits_bytes);
    }
    // DSparkSerialSession invokes legacy correction with confidence_threshold=0.
    // The step graph is independent of chain length and does not emit confidence.
    const auto fallback = dspark_size_head_graph(
        shim, target_output, 1, DSparkHeadGraphMode::fallback_step, false, false, buffer_type);
    retain(result.fallback_head, fallback.arena_bytes, fallback.metadata_bytes);
    retain_scratch(result, result.fallback_head, fallback.kernel_scratch, "fallback head");
    ++result.head_shapes;
    // Fallback first copies candidate hiddens, then projects them. Its logits
    // remain alive while the separate retained step allocator corrects each row.
    // A request's admitted padded-hidden buffer is not this additional copy.
    result.fallback_candidate_hidden_bytes =
        multiply(multiply(size_t(candidates), size_t(d.core.n_embd)), sizeof(float));
    result.transient_host_capacity_bytes =
        add(result.hidden_logits_host_bytes, result.fallback_candidate_hidden_bytes);
    result.transient_peak_bytes =
        add(result.hidden_logits.charged_bytes, result.transient_host_capacity_bytes);
    // These four vectors use fill assign, not push_back/resize growth. In the
    // qualified fixed-window profile each is allocated at its fixed maximum
    // once and then reused. The libstdc++ fill-assign path allocates exactly n
    // when it exceeds capacity. Allocator headers/usable-size padding must be
    // charged by the physical host consumer; no arbitrary allowance is added.
    result.draft_host_padding_bytes = multiply(
        multiply(multiply(size_t(d.core.n_layer), size_t(d.core.head_dim)), size_t(d.core.n_swa)),
        sizeof(float));
    result.draft_host_mask_bytes =
        multiply(add(size_t(d.core.n_swa), size_t(d.block_size)), sizeof(float));
    result.draft_host_scale_bytes = multiply(multiply(size_t(d.core.n_layer), 3), sizeof(float));
    result.draft_host_cache_bytes =
        add(add(result.draft_host_padding_bytes, result.draft_host_mask_bytes),
            2 * result.draft_host_scale_bytes);
    result.projection_position_bytes = multiply(size_t(request.window_rows), sizeof(int32_t));
    result.transient_peak_bytes =
        std::max(result.transient_peak_bytes, result.projection_position_bytes);
    result.retained_bytes =
        add(result.draft.charged_bytes,
            add(result.greedy_head.charged_bytes, result.fallback_head.charged_bytes));
    for (const auto &slot : result.projections)
        result.retained_bytes = add(result.retained_bytes, slot.charged_bytes);
    result.retained_bytes = add(result.retained_bytes, charge(result.projection_stage_bytes));
    result.retained_bytes = add(result.retained_bytes, result.draft_host_cache_bytes);
    result.total_bytes = add(result.retained_bytes, result.transient_peak_bytes);
    // ggml_backend_cuda_graph_compute clears luce_q8_memo before each new
    // evaluation. Backend sizing rejects MMB's cross-evaluation slot owners,
    // so every complete retained estimate here has that retirement boundary.
    // Cached graph arenas are already summed above; their memos are not.
    if (result.kernel_scratch.complete)
        result.total_with_kernel_scratch =
            add(result.total_bytes, result.kernel_scratch.total_charge);
    return result;
}
} // namespace luce::common
