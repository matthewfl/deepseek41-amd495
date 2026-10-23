#pragma once
#include "deepseek4_paged_target_features.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
struct ggml_backend;
namespace luce::common {
struct DeepSeek4Weights;
struct DeepSeek4StepTelemetry;
struct DeepSeek4PagedCache;
class SeqSlotManager;
class PinnedGraphMetadata;
// One serialized, bounded target round, independent of drafter/sampling policy.
// The synchronous execution owner keeps model, backend, cache, manager and
// pool alive and destroys this round before them. The admitted scratch owner
// survives through the final backend fence; this round must not escape that owner.
class DeepSeek4PagedTargetRound {
public:
    static size_t scratch_bytes(const DeepSeek4Weights & weights,
                                const DeepSeek4PagedCache & cache, size_t capture_layers);
    DeepSeek4PagedTargetRound(ggml_backend * backend, int device,
        const DeepSeek4Weights & weights, DeepSeek4PagedCache & cache,
        SeqSlotManager & slots, int slot, std::vector<int> capture_layers,
        std::shared_ptr<PinnedGraphMetadata> admitted_scratch,
        std::function<void()> poison);
    ~DeepSeek4PagedTargetRound();
    DeepSeek4PagedTargetRound(DeepSeek4PagedTargetRound &&) noexcept;
    DeepSeek4PagedTargetRound(const DeepSeek4PagedTargetRound &) = delete;
    DeepSeek4PagedTargetRound & operator=(const DeepSeek4PagedTargetRound &) = delete;
    // Greedy verification needs only IDs/features. Probability consumers must
    // explicitly retain full logits; default preserves other callers.
    bool verify(const int32_t * tokens, uint32_t count, const uint64_t * adaptive_rows,
                bool want_full_logits = true, DeepSeek4StepTelemetry *telemetry = nullptr);
    bool commit(uint32_t retained_rows);
    bool cancel() noexcept;
    bool poisoned() const noexcept;
    const std::vector<int32_t> & argmax() const;
    const float * logits() const;
    // Tentative verification rows; the caller may inspect/copy but must not
    // append them to durable request context before commit.
    const float * verification_features() const;
    // Accepted-only span, empty before commit or after a failed/cancelled round.
    // Its owner preserves lifetime, not immutability: consume/copy this span
    // before the execution owner reuses the shared admitted scratch.
    DeepSeek4PagedTargetFeatures features() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace luce::common
