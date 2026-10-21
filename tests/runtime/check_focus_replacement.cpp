#ifdef NDEBUG
#error Assertions required
#endif
#include "deepseek4/expert_sample_worker.h"
#include <cassert>
#include <cstdio>
#include <set>
using namespace luce::deepseek4::maintenance;
static void request_volume_and_sparse_validation(bool sparse_expert = false) {
  auto state = std::make_shared<IdleState>();
  state->foreground = 1;
  SampleWorker worker(state);
  std::atomic<bool> complete{false};
  std::atomic<size_t> maximum{0};
  worker.set_evaluator([&](const SampleBatch &batch, const IdleLease &lease) {
    lease.checkpoint();
    maximum = std::max(maximum.load(), batch.samples.size());
    if (batch.layer == 0 && batch.expert == 1) {
      std::set<uint64_t> train, validation;
      for (const auto &sample : batch.samples)
        (sample.split == SampleSplit::train ? train : validation).insert(sample.request_hash);
      // Enough independent identities for two older and two current heldouts,
      // alongside training. No synthetic bypass of the evaluator's threshold.
      complete = train.size() >= 2 && validation.size() >= 4;
    }
    return false;
  });
  uint64_t offered = 0;
  auto offer = [&](int layer, uint64_t generation, uint64_t request, uint64_t position,
                   int first, int count) {
    ds41_sample_record record{};
    record.request_hash = request;
    record.position = position;
    record.values[0] = float(request + position);
    for (int route = 0; route < 6; ++route) {
      record.ids[route] = route < count ? first + route : -1;
      record.routing[route] = route < count ? .1f : 0.f;
    }
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    bool accepted = false;
    while (!(accepted = worker.offer(layer, generation, record)) &&
           std::chrono::steady_clock::now() < end)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(accepted);
    ++offered;
  };
  auto drain = [&] {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (worker.records_processed() < offered && std::chrono::steady_clock::now() < end)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(worker.records_processed() == offered);
  };
  // Fill the original eight focus slots, then replace rare entries with noisy
  // late-layer experts while preserving the recurring early-layer expert.
  offer(0, 1, 6, 0, 1, 6);
  offer(0, 1, 6, 1, 7, 2);
  drain();
  // The sparse variant competes with twelve recurring experts for eight banks.
  // Its validation observations are six requests apart, with an intervening
  // training observation; the old two-request grace loses the first heldout.
  for (uint64_t request = 1; request <= (sparse_expert ? 20 : 17); ++request) {
    const bool validation = sparse_expert ? (request == 1 || request == 7 || request == 13 || request == 19)
                                          : (request == 3 || request == 7 || request == 11 || request == 15);
    const uint64_t identity = request * 5 + (validation ? 0 : 1);
    if (!sparse_expert || validation || request % 6 == 2)
      offer(0, request + 1, identity, 2, 1, 1);
    for (uint64_t row = 0; row < 64; ++row)
      offer(1, request + 1, identity, row + 3,
            29 + (sparse_expert ? 6 * int(row % 2) : 0), 6);
    drain();
  }
  state->foreground = 0;
  ++state->generation;
  worker.wake();
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(4);
  while (!complete && std::chrono::steady_clock::now() < end)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  assert(complete);
  assert(maximum <= 24 && worker.focus_replaced() <= 7 && !worker.failed());
  printf("PASS real worker retained four independent heldouts, sparse_expert=%d, "
         "65 records per request, eight banks, max_rows=%zu replacements=%llu\n",
         int(sparse_expert), maximum.load(), (unsigned long long)worker.focus_replaced());
}

int main() {
  request_volume_and_sparse_validation();
  request_volume_and_sparse_validation(true);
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
       "original 16 MiB pinned pool");
}
