#ifdef NDEBUG
#error Assertions required
#endif
#include "deepseek4/expert_sample_focus.h"
#include <cassert>
#include <cstdio>
#include <map>
using namespace luce::deepseek4::maintenance;
int main() {
  SampleFocusHistory h;
  std::map<std::pair<int, int>, SampleBatch> banks;
  auto &bank = banks[{0, 1}];
  bank.layer = 0;
  bank.expert = 1;
  h.next_record(101);
  h.observe(0, 1, 101, 0);
  h.admitted(0, 1);
  // A/B interleaving is 2 distinct requests, not 128 epochs. Large record volume
  // cannot age out an underfilled bank before another actual request arrives.
  for (int i = 0; i < 128; ++i) {
    const uint64_t request = i % 2 ? 102 : 101;
    h.next_record(request);
    h.observe(0, 2, request, uint64_t(i));
    assert(h.victim(banks, 0, 2) == banks.end());
  }
  assert(h.request_epoch() == 2);
  h.next_record(103);
  h.observe(0, 2, 103, 0);
  assert(h.victim(banks, 0, 2) == banks.begin()); // Rare bank ages out after 2 requests.

  SampleFocusHistory mature;
  std::map<std::pair<int, int>, SampleBatch> mature_banks;
  auto &cohort = mature_banks[{0, 1}];
  for (uint64_t i = 1; i <= 4; ++i) {
    Sample sample;
    sample.request_hash = i;
    sample.split = i <= 2 ? SampleSplit::train : SampleSplit::validation;
    cohort.samples.push_back(sample);
  }
  mature.next_record(1);
  mature.observe(0, 1, 1, 0);
  mature.admitted(0, 1);
  for (uint64_t request = 2; request <= 9; ++request) {
    mature.next_record(request);
    mature.observe(0, 2, request, 0);
    if (request < 9)
      assert(mature.victim(mature_banks, 0, 2) == mature_banks.end());
    else
      assert(mature.victim(mature_banks, 0, 2) == mature_banks.begin());
  }


  // One retained validation is protected before the complete cohort is ready.
  SampleFocusHistory partial;
  std::map<std::pair<int, int>, SampleBatch> partial_banks;
  Sample heldout; heldout.request_hash = 5; heldout.split = SampleSplit::validation;
  partial_banks[{0, 1}].samples.push_back(heldout);
  partial.next_record(5); partial.observe(0, 1, 5, 0); partial.admitted(0, 1);
  for (uint64_t i = 1; i <= 8; ++i) {
    partial.next_record(100 + i); partial.observe(0, 2, 100 + i, 0);
    assert((partial.victim(partial_banks, 0, 2) != partial_banks.end()) == (i == 8));
  }
  // Popular heldout banks still yield at the existing finite tenure boundary.
  SampleFocusHistory finite;
  std::map<std::pair<int, int>, SampleBatch> finite_banks;
  finite_banks[{0, 1}].samples.push_back(heldout);
  for (uint64_t i = 1; i <= 33; ++i) {
    finite.next_record(i); finite.observe(0, 1, i, 0);
    if (i == 1) finite.admitted(0, 1);
    finite.observe(0, 2, i, 0);
    assert((finite.victim(finite_banks, 0, 2) != finite_banks.end()) == (i == 33));
  }

  // Recurring stable experts survive 64 unrelated records per request, including
  // sparse validation. Eight slots and 32-request tenure remain finite bounds.
  SampleFocusHistory stable;
  std::map<std::pair<int, int>, SampleBatch> held;
  held[{0, 1}].expert = 1;
  for (uint64_t request = 1; request <= 40; ++request) {
    stable.next_record(request);
    stable.observe(0, 1, request, 0);
    if (request == 1)
      stable.admitted(0, 1);
    for (uint64_t row = 1; row <= 64; ++row) {
      stable.next_record(request);
      stable.observe(0, 2, request, row);
      if (request < 33)
        assert(stable.victim(held, 0, 2) == held.end());
    }
    if (request == 33)
      assert(stable.victim(held, 0, 2) == held.begin()); // No forever pinning.
  }
  assert(!SampleFocusHistory::valid(-1, 0) && !SampleFocusHistory::valid(40, 0) &&
         !SampleFocusHistory::valid(0, 384));
  printf("PASS distinct-request retention, interleaving, rare turnover, finite tenure; bytes=%zu\n",
         sizeof(h));
}
