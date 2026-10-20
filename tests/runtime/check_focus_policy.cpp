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
  std::map<std::pair<int, int>, SampleBatch> b;
  auto &bank = b[{0, 1}];
  bank.layer = 0;
  bank.expert = 1;
  for (int i = 0; i < 4; ++i) {
    Sample s;
    s.request_hash = i;
    s.split = i < 2 ? SampleSplit::train : SampleSplit::validation;
    bank.samples.push_back(s);
  }
  h.next_record();
  h.observe(0, 1, 1, 1);
  for (int i = 0; i < 255; ++i) {
    h.next_record();
    h.observe(0, 2, i + 10, i);
    assert(h.victim(b, 0, 2) == b.end());
  }
  h.next_record();
  h.observe(0, 2, 999, 999);
  assert(h.victim(b, 0, 2) == b.begin());
  assert(!SampleFocusHistory::valid(-1, 0) &&
         !SampleFocusHistory::valid(40, 0) &&
         !SampleFocusHistory::valid(0, 384));
  printf("PASS ready cohort256-record grace, incoming distinct-request floor "
         "and bounded history bytes=%zu\n",
         sizeof(h));
}
