#include "deepseek4/adaptive_hot_policy.h"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace luce::deepseek4;
int main() {
  AdaptiveExpertKey old{0, 0}, current{1, 0}, victim{2, 0};
  std::map<AdaptiveExpertKey, double> wanted{{old, 100}, {current, 8}};
  std::map<AdaptiveExpertKey, double> usage{
      {old, 100}, {current, 0}, {victim, 3}};
  // The request sequence shifts. Old expert receives no routes; new expert
  // becomes active. Both candidates retain their pending identity.
  for (int window = 0; window < 16; ++window)
    usage[old] *= .8;
  usage[current] = 8;
  assert(wanted[old] > wanted[current]); // the old stale-map behavior is wrong
  refresh_pending_priorities(wanted, [&](auto key) { return usage.at(key); });
  auto rank = rank_upgrade_candidates(wanted, 64);
  assert(rank.size() == 2 && rank.front().first == current);
  assert(std::abs(wanted[old] - 100 * std::pow(.8, 16)) < 1e-12);
  assert(wanted[current] > usage[victim] * 1.2);
  assert(wanted[old] <=
         usage[victim] * 1.2); // cold expert cannot evict current hot
  // Backoff expiration restores pending intent without invented priority.
  wanted.erase(old);
  wanted.emplace(old, usage[old]);
  refresh_pending_priorities(wanted, [&](auto key) { return usage.at(key); });
  assert(wanted[old] <= usage[victim] * 1.2);
  assert(wanted[old] + 2 >
         usage[victim] * 1.2); // demonstrates the removed retry bias
  // Continued idle decay affects pending and active ranking identically.
  for (auto &item : usage)
    item.second *= .8;
  refresh_pending_priorities(wanted, [&](auto key) { return usage.at(key); });
  rank = rank_upgrade_candidates(wanted, 1);
  assert(rank.front().first == current &&
         std::abs(wanted[current] - 6.4) < 1e-12);
  std::cout << "PASS sequence-shift/idle-decay: pending priority follows "
               "current EWMA; retry restores intent without +2 promotion bias; "
               "current hot victim protected\n";
}
