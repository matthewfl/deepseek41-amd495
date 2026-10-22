#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace luce::deepseek4 {
struct ExpertPromotionInfo {
    double frequency = 0, score = 0, error_reference = 0, load_reference_ns = 0;
    uint64_t last_window = 0, error_version = 0, load_ns = 0, load_bytes = 0;
    std::optional<double> compact_error;
};
// Expert-local evidence only. The caller serializes updates with registry policy.
struct ExpertPromotionEvidence {
    uint64_t error_version = 0, load_ns = 0, load_bytes = 0;
    std::optional<double> compact_error;

    bool observe_error(uint64_t observed, uint64_t current, double error) {
        if (observed != current || !std::isfinite(error) || error < 0)
            return false;
        error_version = current;
        compact_error = error;
        return true;
    }
    void publication(uint64_t version, std::optional<double> error) {
        compact_error.reset();
        error_version = version;
        if (error)
            observe_error(version, version, *error);
    }
    void loaded(uint64_t ns, uint64_t bytes) {
        if (ns && bytes) {
            load_ns = ns;
            load_bytes = bytes;
        }
    }
};
struct ExpertPromotionReferences {
    double error = 0, load_ns = 0;
    void observe_error(double value) {
        if (std::isfinite(value) && value > 0)
            error = error > 0 ? .8 * error + .2 * value : value;
    }
    void observe_load(uint64_t value) {
        if (value)
            load_ns = load_ns > 0 ? .8 * load_ns + .2 * double(value) : double(value);
    }
};
inline double expert_promotion_score(double frequency, uint64_t current_version,
                                    const ExpertPromotionEvidence &evidence,
                                    const ExpertPromotionReferences &reference) {
    if (!(frequency > 0) || !std::isfinite(frequency))
        return 0;
    double quality = 1, cost = 1;
    if (reference.error > 0) {
        const double error = evidence.compact_error && evidence.error_version == current_version
            ? *evidence.compact_error : reference.error;
        // Stable normalized ratio without overflow; quality stays in [1,2].
        quality += error > reference.error ? 1 / (1 + reference.error / error)
                                           : (error / reference.error) / (1 + error / reference.error);
    }
    if (reference.load_ns > 0)
        cost += evidence.load_ns ? double(evidence.load_ns) / reference.load_ns : 1;
    return frequency * (quality / cost);
}
} // namespace luce::deepseek4
