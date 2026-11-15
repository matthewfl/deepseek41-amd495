#include "deepseek4/adaptive_hot_policy.h"
#include <cassert>
#include <iostream>
#include <random>
using namespace luce::deepseek4;
int main() {
  // A broad journal can mark every remaining baseline pair recent. With no
  // new tokens the clock never advances: ranking must still choose a victim.
  ColdPairPriority best;
  int selected=-1;
  for(int i=0;i<384;++i) {
    auto candidate=cold_pair_priority({ColdPairMember{false,16,double(384-i),73731},
        ColdPairMember{false,16,0,73731}},73731);
    assert(candidate); // old hard age veto made every pair ineligible
    if(prefer_cold_pair(*candidate,best)){best=*candidate;selected=i;}
  }
  assert(selected==383 && best.frequency==1);
  auto partial=cold_pair_priority({ColdPairMember{true,4,999,73731},
      ColdPairMember{false,16,1,73731}},73731);
  assert(partial && partial->preparations==1 && partial->frequency==1);
  assert(!cold_pair_priority({ColdPairMember{true,4},ColdPairMember{true,1}},73731));
  assert(!cold_pair_priority({ColdPairMember{false,1},ColdPairMember{false,16}},73731));
  assert(!cold_pair_priority({ColdPairMember{false,4},ColdPairMember{false,16}},73731));
  auto aged_pair=cold_pair_priority({ColdPairMember{false,16,1,73729},ColdPairMember{}},73731);
  assert(aged_pair && !aged_pair->recently_used);
  auto future=cold_pair_priority({ColdPairMember{false,16,1,UINT64_MAX},ColdPairMember{}},1);
  assert(future && future->recently_used); // no unsigned age wraparound

  assert(prefer_cold_pair({2,false,1000},{2,true,1})); // old first
  assert(prefer_cold_pair({1,true,1000},{2,false,1})); // finish sibling first
  assert(prefer_cold_pair({2,true,1},{2,true,2}));
  assert(!prefer_cold_pair({2,true,2},{2,true,2})); // stable exact ties
  constexpr int L = 40, E = 384;
  std::mt19937 random(1017);
  for (int trial = 0; trial < 100; ++trial) {
    std::vector<AdaptiveExpertKey> active;
    std::set<AdaptiveExpertKey> pending;
    std::vector<double> scores(L * E);
    std::vector<bool> is_hot(L * E, false);
    for (int n = 0; n < 14; ++n) {
      int i;
      do {
        i = random() % (L * E);
      } while (is_hot[i]);
      is_hot[i] = true;
      scores[i] = double(random() % 20);
      active.push_back({i / E, i % E});
      if (n % 5 == 0)
        pending.insert(active.back());
    }
    auto rank = rank_hot_versions(active, pending, [&](const auto &k) {
      return scores[k.layer * E + k.expert];
    });
    for (const auto &actual : rank) {
      bool found = false;
      AdaptiveExpertKey reference{};
      double weakest = 0;
      for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e) {
          AdaptiveExpertKey k{l, e};
          int i = l * E + e;
          if (!is_hot[i] || pending.count(k))
            continue;
          if (!found || scores[i] < weakest) {
            found = true;
            reference = k;
            weakest = scores[i];
          }
        }
      assert(found && actual == reference);
      pending.insert(reference);
    }
    assert(pending.size() == active.size());
  }
  std::map<AdaptiveExpertKey, double> wanted;
  for (int l = 0; l < L; ++l)
    for (int e = 0; e < E; ++e)
      wanted[{l, e}] = double(l * E + e); // strict legacy priority
  auto bounded = rank_upgrade_candidates(wanted, 64);
  std::vector<std::pair<AdaptiveExpertKey, double>> old(wanted.begin(),
                                                        wanted.end());
  std::sort(old.begin(), old.end(),
            [](const auto &a, const auto &b) { return a.second > b.second; });
  assert(bounded.size() == 64);
  for (size_t i = 0; i < 64; ++i)
    assert(bounded[i] == old[i]);
  wanted.clear();
  for (int e = 0; e < 100; ++e)
    wanted[{0, e}] = 2;
  bounded = rank_upgrade_candidates(wanted, 64);
  for (int e = 0; e < 64; ++e)
    assert(bounded[e].first.expert == e);
  wanted.clear();
  std::set<AdaptiveExpertKey> backoff;
  for (int e = 0; e < 64; ++e) {
    wanted[{0, e}] = 100;
    backoff.insert({0, e});
  }
  wanted[{1, 0}] = 1;
  bounded = rank_upgrade_candidates(
      wanted, 64, [&](const auto &key) { return !backoff.count(key); });
  assert(bounded.size() == 1 && bounded.front().first.layer == 1);
  std::cout << "PASS full15360-expert legacy victim oracle:100random14-hot "
               "rosters,retiring exclusions,frequency ties,key ordering; "
               "bounded64highest-priority candidates and deterministic "
               "equal-score order\n";
}
