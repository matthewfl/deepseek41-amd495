#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <map>
#include <memory_resource>
#include <set>
#include <tuple>
#include <vector>
namespace luce::deepseek4 {
struct AdaptiveExpertKey {
    int layer, expert;
    bool operator<(const AdaptiveExpertKey &o) const {
        return layer < o.layer || (layer == o.layer && expert < o.expert);
    }
    bool operator==(const AdaptiveExpertKey &o) const {
        return layer == o.layer && expert == o.expert;
    }
};
// Finishing one sibling releases an original allocation sooner. Otherwise
// prefer older pairs, then lower observed frequency. Recent bulk usage is a
// preference, never a permanent veto while the journal clock is idle.
struct ColdPairPriority {
    int preparations = 3;
    bool recently_used = true;
    double frequency = 0;
};
struct ColdPairMember {
    bool owned = false;
    int format = 16;
    double frequency = 0;
    uint64_t last_window = 0;
};
inline std::optional<ColdPairPriority> cold_pair_priority(
        const std::array<ColdPairMember,2> &members,uint64_t snapshot) {
    ColdPairPriority priority{0,false,0};
    for(const auto &member:members) {
        if(member.owned)continue;
        if(member.format!=16)return std::nullopt;
        ++priority.preparations;
        priority.frequency+=member.frequency;
        priority.recently_used |= member.last_window && (snapshot<member.last_window ||
            snapshot-member.last_window<2);
    }
    if(!priority.preparations)return std::nullopt;
    return priority;
}
inline bool prefer_cold_pair(const ColdPairPriority &candidate,const ColdPairPriority &current) {
    return std::tie(candidate.preparations,candidate.recently_used,candidate.frequency) <
           std::tie(current.preparations,current.recently_used,current.frequency);
}
// Only live hot versions can be victims. The complete cold roster is
// irrelevant.
template <class Active, class Pending, class Score>
inline std::pmr::vector<AdaptiveExpertKey>
rank_hot_versions(const Active &active, const Pending &pending, Score score,
                  std::pmr::memory_resource *resource = std::pmr::get_default_resource()) {
    std::pmr::vector<AdaptiveExpertKey> result(resource);
    result.reserve(active.size());
    for (const auto &key : active)
        if (!pending.count(key))
            result.push_back(key);
    std::sort(result.begin(), result.end(), [&](const auto &a, const auto &b) {
        const double x = score(a), y = score(b);
        return x < y || (x == y && a < b);
    });
    return result;
}
template <class Wanted, class Eligible>
inline std::pmr::vector<std::pair<AdaptiveExpertKey, double>>
rank_upgrade_candidates(const Wanted &wanted, size_t limit, Eligible eligible,
                        std::pmr::memory_resource *resource = std::pmr::get_default_resource()) {
    std::pmr::vector<std::pair<AdaptiveExpertKey, double>> result(resource);
    result.reserve(wanted.size());
    for (const auto &candidate : wanted)
        if (eligible(candidate.first))
            result.push_back(candidate);
    const size_t n = std::min(limit, result.size());
    std::partial_sort(result.begin(), result.begin() + n, result.end(),
                      [](const auto &a, const auto &b) {
                          return a.second > b.second || (a.second == b.second && a.first < b.first);
                      });
    result.resize(n);
    return result;
}
inline auto rank_upgrade_candidates(const std::map<AdaptiveExpertKey, double> &wanted,
                                    size_t limit) {
    return rank_upgrade_candidates(wanted, limit, [](const auto &) { return true; });
}
// Pending membership expresses intent, not a permanent historical score.
// Use the same current usage window as the active-hot victim ranking.
template <class Wanted, class Score>
inline void refresh_pending_priorities(Wanted &wanted, Score score) {
    for (auto &candidate : wanted)
        candidate.second = score(candidate.first);
}
} // namespace luce::deepseek4
