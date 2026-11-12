#pragma once
// Opt-in qualification policy only. Production leaves the environment unset.
#include <cstdint>
#include <cstdlib>
#include <cerrno>
#include <stdexcept>
#include <string>
namespace luce::deepseek4 {
inline bool expert_churn_can_demote(int active_format, int fallback_format, bool fallback_resident) {
    return active_format == 4 && fallback_format == 16 && fallback_resident;
}
struct ExpertChurnTestPolicy {
    bool enabled = false;
    uint64_t seed = 0, random = 0, last_step = 0;
    uint64_t attempts = 0, demotions = 0, upgrade_requests = 0, retired_bytes = 0;
    explicit ExpertChurnTestPolicy(const char *value = nullptr) {
        if (!value) return;
        if (!*value || std::string(value).find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("invalid expert churn test seed");
        char *end = nullptr;
        errno = 0;
        seed = std::strtoull(value, &end, 10);
        if (errno || !end || *end) throw std::invalid_argument("invalid expert churn test seed");
        random = seed; enabled = true;
    }
    bool due(uint64_t step) {
        if (!enabled || step < last_step || step - last_step < 4) return false;
        last_step = step; ++attempts; return true;
    }
    uint64_t pick(uint64_t count) {
        if (!count) throw std::invalid_argument("empty expert churn candidate set");
        // SplitMix64: deterministic including seed zero; no shared RNG state.
        uint64_t z = (random += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return (z ^ (z >> 31)) % count;
    }
};
}
