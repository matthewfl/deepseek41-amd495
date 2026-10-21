#pragma once
#include <array>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace luce::deepseek4 {
enum class RollbackState {
    queued,
    loading,
    capacity_deferred,
    ready,
    persisting,
    published,
    cancelled,
    stale,
    failed
};
struct RollbackQueueFull : std::runtime_error {
    RollbackQueueFull() : std::runtime_error("rollback operation queue is full") {}
};
struct RollbackStatus {
    uint64_t operation = 0, expected_version = 0;
    int layer = -1, expert = -1;
    RollbackState state = RollbackState::queued;
    std::string target_id, error;
};
struct ExpertRollbackInfo {
    uint64_t version = 0;
    bool rollback_available = false;
    std::string current_id, previous_id;
};
// Fixed metadata only: no prior expert payload or per-expert provenance copies.
using RollbackArtifactId = std::array<char, 64>;
inline RollbackArtifactId rollback_artifact_id(const std::string &s) {
    RollbackArtifactId out{};
    if (s.empty())
        return out;
    if (s.size() != 64 || s.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::invalid_argument("invalid rollback artifact identity");
    std::copy(s.begin(), s.end(), out.begin());
    return out;
}
inline std::string rollback_artifact_text(const RollbackArtifactId &id) {
    return id[0] ? std::string(id.begin(), id.end()) : std::string{};
}
struct ExpertRollbackHistory {
    RollbackArtifactId current{}, previous{}, quarantined{};
    bool available = false;
    void publication(const RollbackArtifactId &next) {
        if (next == current)
            return;
        if (next == quarantined && next[0])
            throw std::logic_error("quarantined expert artifact");
        previous = current;
        current = next;
        available = true;
    }
    void restore(const RollbackArtifactId &target) {
        if (!available || target != previous)
            throw std::logic_error("stale rollback target");
        quarantined = current;
        current = target;
        previous = {};
        available = false;
    }
};
} // namespace luce::deepseek4
