#pragma once
#include "expert_promotion_policy.h"
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstddef>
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
struct RollbackRecoveryInfo {
    std::string source_identity, selected_id, quarantined_id;
    bool committed = false, selected_matches_current = false;
    uint64_t discovery_skips = 0;
    bool selected_was_current_at_discovery = false;
    uint64_t observed_version = 0;
};
struct ExpertRollbackInfo {
    uint64_t version = 0;
    bool rollback_available = false;
    std::string current_id, previous_id;
    // Recent actual source-bound discovery evidence; absent is unqualified.
    std::optional<RollbackRecoveryInfo> rollback_recovery;
    std::optional<ExpertPromotionInfo> promotion_policy;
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
// Bounded control metadata, independent of expert payload/version history.
struct RollbackRecoveryRecord {
    int layer = -1, expert = -1;
    RollbackArtifactId source{}, selected{}, quarantined{};
    bool committed = false;
    uint64_t discovery_skips = 0;
    bool selected_was_current_at_discovery = false;
    uint64_t observed_version = 0;
    // Called only while the registry lock protects preferred identity/version.
    void observe_current(const RollbackArtifactId &current, uint64_t version) {
        selected_was_current_at_discovery = selected == current;
        observed_version = version;
    }
};
class RollbackRecoveryHistory {
    std::array<RollbackRecoveryRecord, 8> records_{};
    size_t next_ = 0;

  public:
    void observe(RollbackRecoveryRecord next) {
        for (auto &record : records_) {
            if (record.layer != next.layer || record.expert != next.expert)
                continue;
            if (record.source == next.source && record.selected == next.selected &&
                record.quarantined == next.quarantined && record.committed == next.committed) {
                if (record.selected_was_current_at_discovery) {
                    next.selected_was_current_at_discovery = true;
                    next.observed_version = record.observed_version;
                }
                next.discovery_skips = record.discovery_skips == UINT64_MAX
                    ? UINT64_MAX : record.discovery_skips + 1;
            }
            record = next;
            return;
        }
        records_[next_] = next;
        next_ = (next_ + 1) % records_.size();
    }
    const RollbackRecoveryRecord *find(int layer, int expert) const {
        for (const auto &record : records_)
            if (record.layer == layer && record.expert == expert)
                return &record;
        return nullptr;
    }
};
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
