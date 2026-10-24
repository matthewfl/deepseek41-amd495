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
// A queued replacement keeps its immutable receipt identity even if policy
// becomes quiet before dequeue. Invalid typed work cannot become normal growth.
inline std::optional<uint64_t> native_request_payload_limit(uint64_t receipt_id,
    bool receipt_current, bool paused, bool stopping, uint64_t current_cap,
    uint64_t admitted, uint64_t sampled_headroom, uint64_t receipt_ceiling) {
    if (receipt_id) {
        if (!receipt_current || stopping) return std::nullopt;
        return std::min(current_cap, receipt_ceiling);
    }
    return native_payload_limit(paused, stopping, current_cap, admitted, sampled_headroom);
}
} // namespace luce::common
