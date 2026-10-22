#pragma once
#include <cstdint>
#include <initializer_list>

namespace luce::deepseek4 {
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
} // namespace luce::deepseek4
