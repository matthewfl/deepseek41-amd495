#ifdef NDEBUG
#error Assertions required
#endif
#include "deepseek4/expert_sample_worker.h"
#include <cassert>
#include <cstdio>
using namespace luce::deepseek4::maintenance;
int main() {
  auto state = std::make_shared<IdleState>();
  state->foreground = 1;
  SampleWorker worker(state);
  std::atomic<size_t> largest{0};
  std::atomic<bool> hot{false};
  std::atomic<unsigned> calls{0};
  worker.set_evaluator([&](const SampleBatch &b, const IdleLease &l) {
    l.checkpoint();
    largest = std::max(largest.load(), b.samples.size());
    if (b.expert >= 29 && b.expert <= 34)
      hot = true;
    ++calls;
    return false;
  });
  ds41_sample_record r{};
  r.request_hash = 1;
  r.position = 1;
  for (int j = 0; j < 6; ++j) {
    r.ids[j] = j + 1;
    r.routing[j] = .1f;
  }
  assert(worker.offer(0, 1, r));
  for (int j = 0; j < 6; ++j) {
    r.ids[j] = j < 2 ? j + 7 : -1;
    r.routing[j] = j < 2 ? .1f : 0.f;
  }
  r.position = 2;
  assert(worker.offer(0, 1, r));
  for (int n = 0; n < 120; ++n) {
    r.request_hash = uint64_t(n / 2 + 10);
    r.position = n;
    for (int j = 0; j < 6; ++j) {
      r.ids[j] = 29 + j;
      r.routing[j] = .1f;
    }
    r.values[0] = float(n);
    assert(worker.offer(0, n / 2 + 2, r));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  state->foreground = 0;
  state->generation++;
  worker.wake();
  for (int n = 0; n < 70 && calls < 8; ++n)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  printf("realworker stickyfocus: offered=%llu calls=%u largestbank=%zu "
         "frequentexpertretained=%d\n",
         (unsigned long long)worker.offered(), calls.load(), largest.load(),
         int(hot.load()));
  assert(calls == 8 && largest == 24 && hot && worker.focus_replaced() == 6 &&
         !worker.failed());
  puts("FIX PASS six frequent experts replace rare underfilled banks within "
       "original16MiB pinned pool");
}
