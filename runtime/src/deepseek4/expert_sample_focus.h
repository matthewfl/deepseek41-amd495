#pragma once
#include "expert_maintenance.h"
#include <array>
#include <algorithm>
#include <cstdint>
#include <limits>
namespace luce::deepseek4::maintenance {
// Worker-only bounded observation history. Production allocates this in the
// already-admitted 16 MiB locked sample pool; no inference allocation/IO/lock.
class SampleFocusHistory {
    struct Use {
        uint64_t last_request = 0, last_position = 0,
                 last_request_epoch = 0, admitted_request_epoch = 0, observed_requests = 0;
        uint32_t hits = 0, train_transitions = 0, validation_transitions = 0;
    };
    std::array<Use, 40 * 384> use_{};
    uint64_t request_epoch_ = 0, record_request_epoch_ = 0;
    std::array<uint64_t, 64> recent_requests_{}, recent_epochs_{};
    const Use &get(int layer, int expert) const {
        return use_[size_t(layer) * 384 + size_t(expert)];
    }
    static bool ready(const SampleBatch &bank) {
        std::array<uint64_t, 2> train{}, validation{};
        size_t nt = 0, nv = 0;
        for (const auto &s : bank.samples) {
            auto &ids = s.split == SampleSplit::train ? train : validation;
            auto &n = s.split == SampleSplit::train ? nt : nv;
            bool found = false;
            for (size_t i = 0; i < n; ++i)
                found |= ids[i] == s.request_hash;
            if (!found && n < 2)
                ids[n++] = s.request_hash;
        }
        return nt == 2 && nv == 2;
    }

  public:
    static bool valid(int layer, int expert) {
        return layer >= 0 && layer < 40 && expert >= 0 && expert < 384;
    }
    void next_record(uint64_t request) {
        for (size_t i = 0; i < recent_requests_.size(); ++i) {
            if (recent_epochs_[i] && recent_requests_[i] == request) {
                record_request_epoch_ = recent_epochs_[i];
                return;
            }
        }
        record_request_epoch_ = ++request_epoch_;
        const size_t slot = size_t(request_epoch_ % recent_requests_.size());
        recent_requests_[slot] = request;
        recent_epochs_[slot] = request_epoch_;
    }
    uint64_t request_epoch() const { return request_epoch_; }
    void admitted(int layer, int expert) {
        use_[size_t(layer) * 384 + size_t(expert)].admitted_request_epoch = request_epoch_;
    }
    void observe(int layer, int expert, uint64_t request, uint64_t position) {
        auto &u = use_[size_t(layer) * 384 + size_t(expert)];
        if (u.hits && u.last_request == request && u.last_position == position)
            return;
        if (!u.hits || u.last_request != request) {
            auto &seen = request_split(request) == SampleSplit::train ? u.train_transitions
                                                                      : u.validation_transitions;
            if (seen != std::numeric_limits<uint32_t>::max())
                ++seen;
        }
        // Popularity counts distinct requests in the last 8 observed identities.
        // Concurrent A/B/A/B records therefore supply only 2 votes, regardless
        // of their record volume or adjacency.
        const auto elapsed = request_epoch_ - u.last_request_epoch;
        u.observed_requests = elapsed >= 8 ? 0 : u.observed_requests << elapsed;
        const auto request_age = request_epoch_ - record_request_epoch_;
        if (request_age < 8)
            u.observed_requests |= uint64_t(1) << request_age;
        u.observed_requests &= 255u;
        u.hits = 0;
        for (auto bits = u.observed_requests; bits; bits &= bits - 1)
            ++u.hits;
        u.last_request_epoch = request_epoch_;
        u.last_request = request;
        u.last_position = position;
    }
    uint32_t train_transitions(int layer, int expert) const {
        return get(layer, expert).train_transitions;
    }
    uint32_t validation_transitions(int layer, int expert) const {
        return get(layer, expert).validation_transitions;
    }
    template <class Banks> auto victim(Banks &banks, int layer, int expert) const {
        auto result = banks.end();
        const auto &incoming = get(layer, expert);
        if (incoming.hits < 2)
            return result;
        uint64_t best_score = std::numeric_limits<uint64_t>::max(), oldest = 0;
        for (auto it = banks.begin(); it != banks.end(); ++it) {
            const auto &u = get(it->first.first, it->first.second);
            const auto age = request_epoch_ - u.last_request_epoch;
            const auto tenure = request_epoch_ - u.admitted_request_epoch;
            // A request may contribute many records across all 40 layers. Keep a
            // partially collected cohort through subsequent requests, not merely
            // through the next few layers of the same request. Rare experts lose
            // this protection after 2 requests (4 for a mature cohort).
            const uint64_t grace = ready(it->second) ? 4 : 2;
            const bool fairness_turn = tenure >= 32;
            if (age < grace && !fairness_turn)
                continue;
            const uint64_t score = uint64_t(u.hits) / (1 + age);
            // Continuously active banks get one bounded 32-request collection
            // window. Thereafter equally supported challengers can rotate in.
            if (uint64_t(incoming.hits) < score ||
                (uint64_t(incoming.hits) == score && !fairness_turn))
                continue;
            if (result == banks.end() || score < best_score ||
                (score == best_score && age > oldest)) {
                result = it;
                best_score = score;
                oldest = age;
            }
        }
        return result;
    }
};
static_assert(sizeof(SampleFocusHistory) < 1u << 20,
              "focus metadata must stay within existing sample pool");
} // namespace luce::deepseek4::maintenance
