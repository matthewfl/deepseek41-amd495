#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace luce::deepseek4 {
// A background-policy plan, not a publication or allocation grant. Each expert
// has ONE steady-state payload. The caller reserves transition scratch and
// retains old invocation owners separately until their GPU fences complete.
struct ExpertTierCost {
    size_t low_bytes = 0, native_bytes = 0;
    double route_weight = 0;
};
struct ExpertTierPlan {
    bool fits = false;
    size_t low_floor_bytes = 0, resident_bytes = 0;
    double native_route_share = 0;
    std::vector<bool> native;
};
inline ExpertTierPlan plan_expert_tiers(const std::vector<ExpertTierCost> &experts,
                                       size_t resident_budget) {
    ExpertTierPlan result;
    result.native.resize(experts.size(), false);
    long double total_routes = 0, native_routes = 0;
    for (const auto &expert : experts) {
        if (!expert.low_bytes || expert.native_bytes < expert.low_bytes ||
            !std::isfinite(expert.route_weight) || expert.route_weight < 0)
            throw std::invalid_argument("invalid expert tier cost or route weight");
        if (expert.low_bytes > std::numeric_limits<size_t>::max() - result.low_floor_bytes)
            throw std::overflow_error("expert low-tier floor overflow");
        result.low_floor_bytes += expert.low_bytes;
        total_routes += expert.route_weight;
    }
    result.resident_bytes = result.low_floor_bytes;
    if (result.low_floor_bytes > resident_budget) return result;
    result.fits = true;
    std::vector<size_t> order(experts.size());
    std::iota(order.begin(), order.end(), size_t(0));
    auto density = [&](size_t i) -> long double {
        const auto extra = experts[i].native_bytes - experts[i].low_bytes;
        return extra ? static_cast<long double>(experts[i].route_weight) / extra
                     : std::numeric_limits<long double>::infinity();
    };
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto da = density(a), db = density(b);
        return da > db || (da == db && a < b);
    });
    // Exact coverage ordering for equal-sized experts (the DS41 geometry).
    // For heterogeneous sizes this is a feasible greedy plan, not a proof of
    // an optimal knapsack bound. Telemetry must label it accordingly.
    for (size_t i : order) {
        const auto extra = experts[i].native_bytes - experts[i].low_bytes;
        if (extra > resident_budget - result.resident_bytes) continue;
        result.native[i] = true;
        result.resident_bytes += extra;
        native_routes += experts[i].route_weight;
    }
    result.native_route_share = total_routes ? double(native_routes / total_routes) : 0;
    return result;
}
} // namespace luce::deepseek4
