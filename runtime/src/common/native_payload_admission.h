#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>

namespace luce::common {
// Call under the registry policy mutex, using CURRENT pause/capacity state.
// A physical sample taken outside that mutex is only an additional ceiling;
// it cannot authorize allocations after a newer pressure decision pauses work.
inline std::optional<uint64_t> native_payload_limit(
    bool paused, bool stopping, uint64_t current_cap, uint64_t admitted,
    uint64_t sampled_headroom) {
    if (paused || stopping)
        return std::nullopt;
    const auto sampled_limit = sampled_headroom > UINT64_MAX - admitted
        ? UINT64_MAX : admitted + sampled_headroom;
    return std::min(current_cap, sampled_limit);
}
} // namespace luce::common
