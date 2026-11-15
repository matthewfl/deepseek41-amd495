// Read-only bulk telemetry; no journal copies, GPU work or publication here.
#include "adaptive_mixed_registry.h"

namespace luce::deepseek4 {

common::ExpertUsageSnapshot AdaptiveMixedRegistry::expert_usage_snapshot() const {
    common::ExpertUsageSnapshot out;
    // Capacity is fixed at model registration. Reserve outside the lock so
    // ordinary polling does not allocate while holding the execution mutex.
    size_t count = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        count = layers_.size() * size_t(experts_);
    }
    out.entries.reserve(count);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        out.sequence = usage_snapshot_sequence_;
        if (out.sequence)
            out.age_ms = uint64_t(std::max<int64_t>(0,
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - usage_snapshot_at_).count()));
        for (const auto & [layer_id, layer] : layers_) {
            for (int expert = 0; expert < experts_; ++expert) {
                const auto & usage = layer->usage[size_t(expert)];
                out.entries.push_back({layer_id, expert, usage.count, usage.hot_count,
                    usage.last_window, usage.observed_version, usage.frequency,
                    usage.observed_format});
            }
        }
    }
    return out;
}

} // namespace luce::deepseek4
