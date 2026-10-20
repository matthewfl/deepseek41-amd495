#pragma once
#include "expert_candidate_store.h"
#include "expert_maintenance.h"
#include <array>
#include <cstring>
#include <optional>
namespace luce::deepseek4::quantization {
// Bounded process-local quarantine, scoped to authenticated official+incumbent
// source identity. A new process starts empty. No payload or exception strings.
class RestartQuarantine {
    struct Entry {
        std::array<char, 64> source{}, id{};
        bool used = false;
    };
    std::array<Entry, 64> entries_{};
    size_t cursor_ = 0;

  public:
    bool contains(const std::string &source, const std::string &id) const noexcept {
        if (source.size() != 64 || id.size() != 64)
            return false;
        for (const auto &e : entries_)
            if (e.used && std::memcmp(e.source.data(), source.data(), 64) == 0 &&
                std::memcmp(e.id.data(), id.data(), 64) == 0)
                return true;
        return false;
    }
    void reject(const std::string &source, const std::string &id) {
        if (source.size() != 64 || id.size() != 64)
            throw std::invalid_argument("restart quarantine identity");
        if (contains(source, id))
            return;
        auto &e = entries_[cursor_++ % entries_.size()];
        std::memcpy(e.source.data(), source.data(), 64);
        std::memcpy(e.id.data(), id.data(), 64);
        e.used = true;
    }
};
struct RestartChoice {
    std::optional<Candidate> candidate;
    std::string id;
    bool waiting_for_samples = false;
};
// attempt owns temporary candidate until this scope destroys it. recover MUST
// then retire the old source arena BEFORE preparing a new one. This ensures
// corrupt/rejected proposals never accumulate in a monotonic64MiB job arena.
// Only malformed/unreadable proposals enter quarantine, not numerical rejection,
// cancellation, allocation pressure or an insufficient current cohort.
template <class Attempt, class Recover, class Rejected>
RestartChoice try_restart_proposals(const std::vector<StoredCandidate> &proposals,
                                    const std::string &source_key, RestartQuarantine &quarantine,
                                    Attempt attempt, Recover recover, Rejected rejected) {
    if (proposals.size() > 8)
        throw std::invalid_argument("restart attempt bound");
    for (const auto &saved : proposals) {
        if (quarantine.contains(source_key, saved.id))
            continue;
        try {
            auto candidate = attempt(saved);
            if (!candidate)
                return {{}, {}, true};
            if (candidate->accepted)
                return {std::move(candidate), saved.id, false};
        } catch (const Cancelled &) {
            throw;
        } catch (const maintenance::IdleCancelled &) {
            throw;
        } catch (const std::bad_alloc &) {
            throw;
        } catch (const std::exception &e) {
            quarantine.reject(source_key, saved.id);
            rejected(saved, e);
        }
        // Local proposal is destroyed before reclaim/reprepare, including its PMR
        // payload and optional resource_owner. No live old allocator survives reset.
        recover();
    }
    return {};
}
} // namespace luce::deepseek4::quantization
