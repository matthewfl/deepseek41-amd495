#pragma once
#include "deepseek4_dspark_target.h"
#include <functional>
#include <memory>

struct ggml_backend;
namespace luce::common {
struct DeepSeek4Weights;
struct DeepSeek4PagedCache;
class SeqSlotManager;
class PinnedGraphMetadata;
class DeepSeek4PagedTargetRound;

// Production bridge from the shared DSpark draft/accept loop to one paged
// slot. The synchronous engine owns cache, manager, backend and model lifetime.
// Its admitted round scratch may be shared with other slots only serially.
class DeepSeek4PagedDSparkTarget final : public DSparkTargetOperations {
public:
    DeepSeek4PagedDSparkTarget(ggml_backend * backend, int device,
        const DeepSeek4Weights & weights, DeepSeek4PagedCache & cache,
        SeqSlotManager & slots, int slot, std::vector<int> capture_layers,
        std::shared_ptr<PinnedGraphMetadata> admitted_scratch,
        std::function<void()> poison);
    ~DeepSeek4PagedDSparkTarget() override;
    void prefetch_seed(int32_t token, int position) override;
    void prefetch_cohort(const int32_t *, size_t, int position) override;
    void cancel_seed() noexcept override;
    void set_telemetry(DeepSeek4StepTelemetry *value) override { telemetry_ = value; }
    bool verify(const std::vector<int32_t> & tokens, int position,
                std::vector<int32_t> & argmax, std::vector<float> * logits,
                std::vector<float> & features) override;
    bool verify_bounded(const std::vector<int32_t> & tokens, int position,
        std::vector<int32_t> & argmax, DSparkSpan<float> logits,
        DSparkSpan<float> features) override;
    bool commit(int retained_rows) override;
    void cancel() noexcept override;
    int position() const override;
    int max_context() const override;
    bool poisoned() const noexcept { return poisoned_; }
private:
    ggml_backend * backend_;
    int device_;
    const DeepSeek4Weights & weights_;
    DeepSeek4PagedCache & cache_;
    SeqSlotManager & slots_;
    int slot_;
    uint64_t generation_;
    std::vector<int> capture_layers_;
    std::shared_ptr<PinnedGraphMetadata> scratch_;
    std::function<void()> poison_;
    std::unique_ptr<DeepSeek4PagedTargetRound> round_;
    bool poisoned_ = false;
    DeepSeek4StepTelemetry *telemetry_ = nullptr; // request-owned, synchronous use only
    bool current_slot() const noexcept;
    void mark_poisoned() noexcept;
};
} // namespace luce::common
