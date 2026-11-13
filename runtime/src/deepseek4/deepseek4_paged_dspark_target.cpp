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
    const size_t rows = tokens.size();
    if (rows > 5) return false;
    features.resize(rows * capture_layers_.size() * size_t(weights_.n_embd));
    if (logits) logits->resize(rows * size_t(weights_.n_vocab));
    return verify_bounded(tokens, expected_position, argmax,
        logits ? DSparkSpan<float>{logits->data(), logits->size()} : DSparkSpan<float>{},
        {features.data(), features.size()});
}
bool DeepSeek4PagedDSparkTarget::verify_bounded(
        const std::vector<int32_t> & tokens, int expected_position,
        std::vector<int32_t> & argmax, DSparkSpan<float> logits, DSparkSpan<float> features) {
    argmax.clear();
    if (round_ || poisoned_ || !current_slot() || tokens.empty() || tokens.size() > 5 ||
        expected_position != slots_.slot(slot_).cur_pos ||
        !features.data() || features.size() < tokens.size() * capture_layers_.size() * size_t(weights_.n_embd) ||
        (!logits.empty() && (!logits.data() || logits.size() < tokens.size() * size_t(weights_.n_vocab)))) return false;
    try {
        round_ = std::make_unique<DeepSeek4PagedTargetRound>(backend_, device_, weights_, cache_,
            slots_, slot_, capture_layers_, scratch_, [this] { mark_poisoned(); });
        const uint64_t * rows = nullptr;
        if (weights_.adaptive_runtime)
            rows = reinterpret_cast<const uint64_t *>(
                weights_.adaptive_runtime->verification_rows(expected_position,tokens.size(),slots_.slot(slot_).serving_profile));
        DeepSeek4StepTelemetryInvocation invocation(telemetry_);
        const bool verified = round_->verify(tokens.data(), uint32_t(tokens.size()), rows,
            !logits.empty(), invocation.sink ? &invocation.value : nullptr);
        if (!verified) {
            cancel();
            return false;
        }
        argmax = round_->argmax();
        if (argmax.size() != tokens.size()) {
            cancel();
            return false;
        }
        const size_t feature_values = tokens.size() * capture_layers_.size() * size_t(weights_.n_embd);
        std::copy_n(round_->verification_features(), feature_values, features.data());
        if (!logits.empty()) std::copy_n(round_->logits(), tokens.size() * size_t(weights_.n_vocab), logits.data());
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
void DeepSeek4PagedDSparkTarget::prefetch_seed(int32_t token,int expected_position) {
    if(!round_ && !poisoned_ && current_slot() && expected_position==position())
        (void)deepseek4_paged_engram_prefetch_seed(backend_,weights_,cache_,token,expected_position,slot_);
}
void DeepSeek4PagedDSparkTarget::prefetch_cohort(const int32_t *tokens,size_t count,int expected_position) {
    if(!round_ && !poisoned_ && current_slot() && expected_position==position())
        (void)deepseek4_paged_engram_prefetch_cohort(weights_,cache_,tokens,count,expected_position,slot_);
}
void DeepSeek4PagedDSparkTarget::cancel_seed() noexcept {
    deepseek4_paged_engram_cancel_seed(cache_);
}
void DeepSeek4PagedDSparkTarget::cancel() noexcept {
    cancel_seed();
    if (round_ && !round_->cancel()) mark_poisoned();
    round_.reset();
}
int DeepSeek4PagedDSparkTarget::position() const {
    if (!current_slot()) throw std::logic_error("stale paged DSpark slot");
    return slots_.slot(slot_).cur_pos;
}
int DeepSeek4PagedDSparkTarget::max_context() const { return slots_.max_context(); }
} // namespace luce::common
