#pragma once
#include <cstdint>
#include <array>
namespace luce::deepseek4 {
// Capacity profiles whose complete <=5-row verifier and prefill owner envelopes
// are derived below. This does not authorize a wider batched MTP verifier.
inline bool typed_startup_execution_profile(uint32_t slots, uint32_t context) {
    return slots >= 1 && slots <= 4 && context >= 128 && context <= 524288;
}
// An opt-in wide row class needs the kernel union through configured history,
// independently of the warm cache/arena horizon. Zero already denotes full.
inline uint32_t startup_kernel_pool_history_ceiling(int requested_rows,uint32_t warm,
                                                   uint32_t configured) noexcept {
    return requested_rows==8192 && warm && warm<configured ? configured : warm;
}
// Image models retain the full context but can select a smaller execution
// floor before displacing baseline payload under host-memory pressure.
inline std::array<int,3> startup_execution_tier_rows(uint32_t slots, bool images,
                                                   uint32_t context = 524288, int requested_rows = 4096) {
    (void)slots;
    // Only an explicit existing chunk=8192 request expands the startup union.
    // Defaults and unsupported larger chunk values retain historical tiers.
    std::array<int,3> rows=requested_rows==8192
        ? std::array<int,3>{8192,4096,images ? 1280 : 2048}
        : std::array<int,3>{4096,3072,images ? 1280 : 2048};
    for (int &row : rows) {
        if (uint32_t(row) <= context) continue;
        row = 128;
        for (int candidate : {8192,4096, 3072, 2048, 1280, 512, 256, 128}) {
            if (candidate == 1280 && !images) continue;
            if (uint32_t(candidate) <= context) { row = candidate; break; }
        }
    }
    return rows;
}
} // namespace luce::deepseek4
