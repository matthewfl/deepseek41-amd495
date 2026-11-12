#pragma once
#include <cstdint>
#include <vector>

namespace luce::common {
// A gathered step writes compressed KV only in each row's current logical
// page. Earlier pages may be shared immutable prefixes, at the SAME logical
// position. Build the complete writer set first: a later lane's write must
// also reject an earlier lane that would read that physical page.
inline bool paged_step_aliases_valid(uint32_t physical_blocks, uint32_t page_tokens,
                                     const int64_t *positions, const int32_t *slots,
                                     uint32_t lanes, const int32_t *tables, uint32_t stride) {
    if (!physical_blocks || !page_tokens || !positions || !slots || !lanes || !tables || !stride)
        return false;
    std::vector<int32_t> writers(physical_blocks, -1);
    std::vector<int64_t> logical_owner(physical_blocks, -1);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (slots[lane] < 0) continue;
        if (positions[lane] < 0) return false;
        const uint64_t last = uint64_t(positions[lane]) / page_tokens;
        if (last >= stride) return false;
        const int32_t physical = tables[size_t(lane) * stride + last];
        if (physical < 0 || uint32_t(physical) >= physical_blocks ||
            (writers[size_t(physical)] >= 0 && writers[size_t(physical)] != slots[lane]))
            return false;
        writers[size_t(physical)] = slots[lane];
    }
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (slots[lane] < 0) continue;
        const uint64_t last = uint64_t(positions[lane]) / page_tokens;
        for (uint64_t logical = 0; logical <= last; ++logical) {
            const int32_t physical = tables[size_t(lane) * stride + logical];
            if (physical < 0 || uint32_t(physical) >= physical_blocks ||
                (writers[size_t(physical)] >= 0 && writers[size_t(physical)] != slots[lane]) ||
                (logical_owner[size_t(physical)] >= 0 && logical_owner[size_t(physical)] != int64_t(logical)))
                return false;
            logical_owner[size_t(physical)] = int64_t(logical);
        }
    }
    return true;
}
} // namespace luce::common
