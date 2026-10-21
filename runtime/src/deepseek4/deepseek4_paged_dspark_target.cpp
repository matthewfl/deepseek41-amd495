#include "deepseek4_paged_dspark_target.h"
#include "deepseek4_paged_target.h"
#include "deepseek4_internal.h"
#include "adaptive_mixed_registry.h"
#include "common/concurrency/seq_slot_manager.h"
#include "common/pinned_graph_metadata.h"
#include <stdexcept>
#include <utility>

namespace luce::common {
DeepSeek4PagedDSparkTarget::DeepSeek4PagedDSparkTarget(
        ggml_backend * backend, int device, const DeepSeek4Weights & weights,
        DeepSeek4PagedCache & cache, SeqSlotManager & slots, int slot,
        std::vector<int> capture_layers, std::shared_ptr<PinnedGraphMetadata> scratch,
        std::function<void()> poison)
    : backend_(backend), device_(device), weights_(weights), cache_(cache), slots_(slots),
      slot_(slot), generation_(0), capture_layers_(std::move(capture_layers)),
      scratch_(std::move(scratch)), poison_(std::move(poison)) {
    if (!backend_ || slot_ < 0 || slot_ >= slots_.slot_count() ||
        !slots_.slot(slot_).decoding() || uint32_t(slots_.max_context()) != cache_.plan.max_ctx ||
        !scratch_ || !poison_ || capture_layers_.empty() ||
        scratch_->size() < DeepSeek4PagedTargetRound::scratch_bytes(weights_, cache_, capture_layers_.size()))
        throw std::invalid_argument("paged DSpark target ownership/geometry");
    generation_ = slots_.slot(slot_).handle.generation;
}
DeepSeek4PagedDSparkTarget::~DeepSeek4PagedDSparkTarget() { cancel(); }
bool DeepSeek4PagedDSparkTarget::current_slot() const noexcept {
    return slot_ >= 0 && slot_ < slots_.slot_count() && slots_.slot(slot_).decoding() &&
           slots_.slot(slot_).handle.generation == generation_;
}
void DeepSeek4PagedDSparkTarget::mark_poisoned() noexcept {
    poisoned_ = true;
    try { poison_(); } catch (...) {}
}
bool DeepSeek4PagedDSparkTarget::verify(
        const std::vector<int32_t> & tokens, int expected_position,
        std::vector<int32_t> & argmax, std::vector<float> * logits,
        std::vector<float> & features) {
    argmax.clear();
    features.clear();
    if (logits) logits->clear();
    if (round_ || poisoned_ || !current_slot() || tokens.empty() || tokens.size() > 5 ||
        expected_position != slots_.slot(slot_).cur_pos) return false;
    try {
        round_ = std::make_unique<DeepSeek4PagedTargetRound>(backend_, device_, weights_, cache_,
            slots_, slot_, capture_layers_, scratch_, [this] { mark_poisoned(); });
        const uint64_t * rows = nullptr;
        if (weights_.adaptive_runtime)
            rows = reinterpret_cast<const uint64_t *>(
                weights_.adaptive_runtime->verification_rows(expected_position, tokens.size()));
        if (!round_->verify(tokens.data(), uint32_t(tokens.size()), rows)) {
            cancel();
            return false;
        }
        argmax = round_->argmax();
        if (argmax.size() != tokens.size()) {
            cancel();
            return false;
        }
        const size_t feature_values = tokens.size() * capture_layers_.size() * size_t(weights_.n_embd);
        features.assign(round_->verification_features(),
                         round_->verification_features() + feature_values);
        if (logits) logits->assign(round_->logits(),
                                    round_->logits() + tokens.size() * size_t(weights_.n_vocab));
        return true;
    } catch (...) {
        cancel();
        throw;
    }
}
bool DeepSeek4PagedDSparkTarget::commit(int retained_rows) {
    if (!round_ || poisoned_ || !current_slot() || retained_rows < 0) return false;
    try {
        if (!round_->commit(uint32_t(retained_rows))) {
            cancel();
            return false;
        }
        round_.reset();
        return true;
    } catch (...) {
        cancel();
        throw;
    }
}
void DeepSeek4PagedDSparkTarget::cancel() noexcept {
    if (round_ && !round_->cancel()) mark_poisoned();
    round_.reset();
}
int DeepSeek4PagedDSparkTarget::position() const {
    if (!current_slot()) throw std::logic_error("stale paged DSpark slot");
    return slots_.slot(slot_).cur_pos;
}
int DeepSeek4PagedDSparkTarget::max_context() const { return slots_.max_context(); }
} // namespace luce::common
