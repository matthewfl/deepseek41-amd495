#pragma once
#include "packed_prefill_ffn_graph.h"
#include "ggml-backend.h"
struct ggml_gallocr;
namespace luce::common {
struct DeepSeek4Cache;
struct DeepSeek4StepTelemetry;
class MandatoryWorkspaceBank;
class AdaptivePrefillPhaseWorkspace;
std::shared_ptr<AdaptivePrefillPhaseWorkspace> deepseek4_create_prefill_phase_workspace(
    ggml_backend_t,const DeepSeek4Weights &,std::shared_ptr<MandatoryWorkspaceBank>,std::shared_ptr<const void> generation,size_t request_phase_peak = 0);
size_t deepseek4_prefill_phase_workspace_control_bytes();
void deepseek4_retire_prefill_phase_metadata(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&);
ggml_gallocr *deepseek4_begin_packed_prefill_phase(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&);
void deepseek4_validate_prefill_phase_allocation(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&,ggml_gallocr *);
size_t deepseek4_prefill_phase_arena_highwater(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&);
void deepseek4_end_packed_prefill_phase(const std::shared_ptr<AdaptivePrefillPhaseWorkspace>&);

// One-shot boundary for ONE adaptive bulk layer. Caller supplies independently
// admitted native collapsed/split tensors; residual can be the canonical member
// transport view. Owner retains all three, token-derived hash IDs and journal.
// CPU pre coefficients remain in the member's existing pinned HC transport.
struct AdaptivePrefillLayerBoundary {
    enum class State { Empty, Prepared, Finished, Failed };
    State state = State::Empty;
    ggml_tensor *collapsed = nullptr, *residual_hc = nullptr, *split = nullptr;
    ggml_tensor *hash_ids = nullptr, *journal = nullptr;
    uint64_t request_hash = 0;
    ServingProfile serving_profile=ServingProfile::full;
    int layer = -1, position = -1, rows = 0;
    std::shared_ptr<const void> owner, version_lease, coefficients_owner;
    float *pre_coefficients = nullptr;
    size_t pre_coefficient_count = 0;
    // Bound on successful prepare; finish rejects a different caller/context.
    const DeepSeek4Weights *weights = nullptr;
    DeepSeek4Cache *cache = nullptr;
    ggml_backend_t backend = nullptr;
    uint64_t epoch = 0;
    ggml_tensor *canonical_residual = nullptr;
    int selection_first = -1;
    AdaptivePrefillLayerBoundary() = default;
    AdaptivePrefillLayerBoundary(const AdaptivePrefillLayerBoundary &) = delete;
    AdaptivePrefillLayerBoundary &operator=(const AdaptivePrefillLayerBoundary &) = delete;
    PackedPrefillFfnSegment segment() const {
        if (state != State::Prepared)
            throw std::logic_error("adaptive FFN boundary is not prepared");
        return {collapsed,hash_ids,journal,request_hash,uint64_t(position),owner,serving_profile};
    }
};
inline bool adaptive_prefill_boundary_layout_valid(const AdaptivePrefillLayerBoundary &b) {
    return b.layer >= 0 && b.position >= 0 && b.rows >= 6 && b.rows <= 8192 &&
        b.position <= INT32_MAX-b.rows && b.owner && b.version_lease && b.request_hash &&
        packed_prefill_matrix(b.collapsed,GGML_TYPE_F32,5120,b.rows) &&
        packed_prefill_matrix(b.residual_hc,GGML_TYPE_F32,20480,b.rows) &&
        packed_prefill_matrix(b.split,GGML_TYPE_F32,24,b.rows) &&
        (!b.hash_ids || packed_prefill_matrix(b.hash_ids,GGML_TYPE_I32,6,b.rows)) &&
        b.journal && b.journal->type == GGML_TYPE_I64 && ggml_is_contiguous(b.journal);
}
// Prepare runs attention/Engram and HCpost-attention/HCpre-FFN ONCE, snapshots
// native boundaries and advances that layer's compressor counters/cur_pos ONCE.
// It never runs FFN/capture/HCpost-FFN or publishes the completed layer residual.
// A failed/abandoned boundary is not a rollback: caller must cancel its private
// chunk and must not commit journals/cache as a successfully completed layer.
bool deepseek4_prepare_adaptive_prefill_layer(
    ggml_backend_t, int device, const DeepSeek4Weights &, DeepSeek4Cache &,
    const float *embedding, const int32_t *token_ids,
    AdaptivePrefillLayerBoundary &, DeepSeek4StepTelemetry * = nullptr);
// Caller successfully executed the packed FFN graph and its own capture root.
// Finish fences, runs existing HCpost-FFN, and publishes canonical residual.
// It never reruns attention or advances its compressor counters again. Feature
// capture and chunk journal commit remain the coordinator's explicit next steps.
bool deepseek4_finish_adaptive_prefill_layer(
    ggml_backend_t, const DeepSeek4Weights &, DeepSeek4Cache &,
    AdaptivePrefillLayerBoundary &, ggml_tensor *ffn_output,
    ggml_tensor *capture_completion, DeepSeek4StepTelemetry * = nullptr);
// Fence and retire reproducible phase arenas while preserving private KV,
// selection, runtime control and immutable HC/hash mirrors. A null boundary is
// accepted only for a qualified KV-only one-layer band whose work is fenced;
// zero-work members need no retirement. Keep the member band installed.
void deepseek4_retire_adaptive_prefill_layer_graphs(
    ggml_backend_t, const DeepSeek4Weights &, DeepSeek4Cache &,
    const AdaptivePrefillLayerBoundary *boundary);
} // namespace luce::common
