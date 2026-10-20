#pragma once
#include "expert_maintenance.h"
#include <array>
#include <cstdint>
#include <limits>
namespace luce::deepseek4::maintenance {
// Worker-only bounded observation history. Production allocates this in the
// already-admitted16MiB locked sample pool; no inference allocation/IO/lock.
class SampleFocusHistory {
    struct Use {
        uint64_t last_tick = 0, last_request = 0, last_position = 0, first_request = 0;
        uint32_t hits = 0, train_transitions = 0, validation_transitions = 0;
        bool multiple_requests = false;
    };
    std::array<Use, 40 * 384> use_{};
    uint64_t tick_ = 0;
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
    void next_record() { ++tick_; }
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
        if (!u.hits || tick_ - u.last_tick > 1024) {
            u.hits = 0;
            u.first_request = request;
            u.multiple_requests = false;
        }
        if (u.hits != std::numeric_limits<uint32_t>::max())
            ++u.hits;
        u.multiple_requests |= request != u.first_request;
        u.last_request = request;
        u.last_position = position;
        u.last_tick = tick_;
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
        if (incoming.hits < 3 || !incoming.multiple_requests)
            return result;
        uint64_t best_score = std::numeric_limits<uint64_t>::max(), oldest = 0;
        for (auto it = banks.begin(); it != banks.end(); ++it) {
            const auto &u = get(it->first.first, it->first.second);
            const auto age = tick_ - u.last_tick;
            // Waiting underfilled cohorts get a short grace; a mature/frozen anchor
            // bank gets substantially longer protection, but cannot monopolize
            // forever.
            if (age < (ready(it->second) ? 256 : 16))
                continue;
            const uint64_t score = uint64_t(u.hits) / (1 + age / 64);
            if (uint64_t(incoming.hits) <= score)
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
