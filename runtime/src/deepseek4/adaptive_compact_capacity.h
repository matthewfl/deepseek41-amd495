#pragma once
#include "adaptive_hot_policy.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
namespace luce::deepseek4 {
inline bool compact_incumbent_version_matches(uint64_t expected, uint64_t current, int format) {
    return expected == current && format == 16;
}
// Registry-mutex protected, one bounded intent. No payload ownership or memory
// credit: physical storage must retire/refund before admission succeeds.
struct CompactCapacityIntent {
    AdaptiveExpertKey key{-1, -1};
    uint64_t version = 0;
    size_t bytes = 0;
    std::chrono::steady_clock::time_point deadline{};
    bool request(AdaptiveExpertKey requested, uint64_t expected, size_t amount,
                 std::chrono::steady_clock::time_point now) {
        expire(now);
        if (bytes && (!(key == requested) || version != expected))
            return false;
        key = requested;
        version = expected;
        bytes = amount;
        deadline = now + std::chrono::seconds(60);
        return true;
    }
    void expire(std::chrono::steady_clock::time_point now) {
        if (bytes && now >= deadline)
            clear();
    }
    void clear() {
        key = {-1, -1};
        version = 0;
        bytes = 0;
        deadline = {};
    }
    void complete(AdaptiveExpertKey requested, uint64_t expected) {
        if (bytes && key == requested && version == expected)
            clear();
    }
};
} // namespace luce::deepseek4
