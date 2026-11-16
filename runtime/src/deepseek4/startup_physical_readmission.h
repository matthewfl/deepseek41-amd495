#pragma once
#include <cstdint>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace luce::deepseek4 {
// Immutable geometry receipts include their own raw kernel requirement. The
// owner may retain a larger installed policy, or explicitly shrink after its
// physical borrowers retire. Replace that component exactly once.
inline uint64_t execution_floor_with_kernel_pool(uint64_t floor,uint64_t proved,uint64_t installed) {
    if(proved>floor)throw std::invalid_argument("kernel pool exceeds execution floor");
    const auto rest=floor-proved;
    if(installed>std::numeric_limits<uint64_t>::max()-rest)
        throw std::overflow_error("kernel pool execution floor");
    return rest+installed;
}
// Row fallback must not permanently discard the previously proved kernel
// union. Charge retained pool bytes before checking the physical fit.
inline uint64_t startup_execution_floor_with_pool(uint64_t floor,uint64_t pool,uint64_t retained) {
    if (pool>floor) throw std::invalid_argument("kernel pool exceeds execution floor");
    if (retained<=pool) return floor;
    const auto delta=retained-pool;
    if (delta>std::numeric_limits<uint64_t>::max()-floor)
        throw std::overflow_error("retained kernel pool execution floor");
    return floor+delta;
}
// Used only after immutable target weights have materialized, before any bank
// or paged owner exists. MemAvailable already charges those weights. Everything
// inside the future bank remains reserved, including the opaque platform bound.
inline bool startup_physical_workspace_fits(uint64_t available, uint64_t fixed_workspace,
        uint64_t execution_floor, uint64_t future_nonworkspace, uint64_t host_guard) noexcept {
    for (uint64_t required : {fixed_workspace, execution_floor, future_nonworkspace, host_guard}) {
        if (required > available)
            return false;
        available -= required;
    }
    return true;
}
// Ordered largest to smallest. If full coverage fits no tier, the smallest
// execution owner leaves the most physical capacity for partial residency.
inline size_t select_startup_execution_tier(uint64_t available,
        uint64_t fixed_workspace, const std::array<uint64_t, 3> &floors,
        uint64_t future_nonworkspace, uint64_t host_guard,
        bool baseline_ready = true) noexcept {
    if (!baseline_ready) return floors.size() - 1;
    for (size_t i = 0; i < floors.size(); ++i)
        if (startup_physical_workspace_fits(available, fixed_workspace, floors[i],
                future_nonworkspace, host_guard)) return i;
    return floors.size() - 1;
}
} // namespace luce::deepseek4
