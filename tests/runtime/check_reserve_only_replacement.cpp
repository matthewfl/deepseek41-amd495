#include "common/reserve_only_replacement.h"
#include "common/expert_payload_accounting.h"
#include "common/native_payload_admission.h"
#include <future>
#include <mutex>
#include <thread>
#include <cassert>
#include <iostream>
using namespace luce::common;
// The worker has completed a quiet physical sample, but a newer pressure
// decision wins the policy mutex before it tries to update the payload budget.
// Use the production limit helper and physical/admission accounting together.
static void stale_native_sample(bool reserve_only) {
  constexpr size_t MiB = 1u << 20;
  std::mutex policy;
  ExpertPayloadAccounting payload(1024 * MiB);
  assert(payload.reserve(32 * MiB));
  payload.materialized(32 * MiB);
  uint64_t current_cap = payload.limit;
  bool paused = false;
  bool admitted = true;
  std::promise<void> sampled, proceed;
  auto proceed_future = proceed.get_future();
  std::thread worker([&] {
    const uint64_t old_quiet_headroom = 512 * MiB;
    sampled.set_value();
    proceed_future.wait();
    std::lock_guard<std::mutex> lock(policy);
    const auto limit = native_payload_limit(paused, false, current_cap,
                                           payload.used, old_quiet_headroom);
    admitted = bool(limit);
    if (limit) {
      payload.limit = *limit;
      admitted = payload.reserve(16 * MiB);
    }
  });
  sampled.get_future().wait();
  const auto expected_limit = reserve_only ? 32 * MiB : 16 * MiB;
  {
    std::lock_guard<std::mutex> lock(policy);
    paused = true;
    current_cap = expected_limit;
    payload.limit = expected_limit;
  }
  proceed.set_value();
  worker.join();
  assert(!admitted && payload.limit == expected_limit);
  assert(payload.used == 32 * MiB && payload.physical == 32 * MiB);
  // Already-admitted owners survive lowering the limit and refund only after
  // actual retirement. No stale sample creates a new owner or raises credit.
  payload.retired(32 * MiB, true);
  assert(payload.used == 0 && payload.physical == 0);
}

static void reclaim_grant_race(bool reserve_first) {
  std::mutex mutex;
  ExpertPayloadAccounting payload(4096);
  std::promise<void> sampled, proceed;
  auto ready = proceed.get_future();
  bool admitted = false;
  std::thread worker([&] {
    sampled.set_value();
    ready.wait();
    std::lock_guard<std::mutex> lock(mutex);
    admitted = payload.reserve(1024);
  });
  sampled.get_future().wait();
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (reserve_first) {
      assert(payload.reserve(1024));
      assert(!payload.close_if_empty());
      payload.materialized(1024);
      assert(!payload.close_if_empty());
      payload.retired(1024, true);
    }
    assert(payload.close_if_empty());
  }
  proceed.set_value();
  worker.join();
  assert(!admitted && payload.used == 0 && payload.physical == 0);
  LinuxPressureDecision quiet{};
  quiet.reason = PressureReason::quiet;
  quiet.pause_promotions = false;
  quiet.optional_headroom = 4096;
  payload.limit = expert_memory_allowance(payload.used, quiet).limit;
  assert(payload.reserve(1024)); // Recovery restores capacity; zero is not sticky.
}

int main() {
  reclaim_grant_race(false);
  reclaim_grant_race(true);
  stale_native_sample(true);
  stale_native_sample(false);
  assert(!native_payload_limit(false, true, 1024, 0, 1024));
  assert(native_payload_limit(false, false, UINT64_MAX, UINT64_MAX - 1, 8) == UINT64_MAX);
  constexpr size_t MiB = 1u << 20;
  LinuxPressureDecision decision{true, false, 0, PressureReason::moderate, 0, true};
  ReserveOnlyReplacement episode;
  ExpertPayloadAccounting payload(1024 * MiB); // Unused runway is not owned credit.
  assert(payload.reserve(32 * MiB));
  payload.materialized(32 * MiB);
  assert(payload.reserve(16 * MiB)); // Pending allocation must NOT raise ceiling.
  episode.observe(payload.physical, decision);
  payload.limit = episode.ceiling();
  assert(episode.ceiling() == 32 * MiB && !episode.permits(payload.used));
  payload.retired(16 * MiB, false);
  assert(episode.permits(payload.used));
  assert(compact_replacement_allowed(true, decision, false, false, false));
  // Capacity intent/demotion cannot spend an event-pending or externally
  // leased owner twice: used/physical remain charged until its actual free.
  assert(!payload.reserve(16 * MiB));
  episode.observe(payload.physical, decision);
  assert(episode.ceiling() == 32 * MiB);
  payload.retired(32 * MiB, true);
  assert(payload.used == 0 && payload.physical == 0);
  episode.observe(payload.physical, decision);
  assert(episode.ceiling() == 32 * MiB);
  assert(payload.reserve(16 * MiB));
  payload.materialized(16 * MiB);
  episode.observe(payload.physical, decision);
  assert(episode.ceiling() == 32 * MiB && episode.permits(payload.used));
  assert(!payload.reserve(32 * MiB)); // No ratchet from a replacement allocation.
  assert(ready_publication_allowed(16, true, true, false));
  assert(ready_publication_allowed(1, true, true, false));
  assert(!ready_publication_allowed(1, true, false, false));
  assert(!ready_publication_allowed(1, true, true, true));
  assert(!ready_publication_allowed(16, true, true, true)); // Quality gate remains strict.
  assert(!ready_publication_allowed(4, true, true, false)); // Native growth remains paused.
  assert(!ready_publication_allowed(16, true, false, false));
  assert(!compact_replacement_allowed(true, decision, false, true, false));
  auto transition_episode = episode;
  transition_episode.observe(payload.physical, decision, true);
  assert(!transition_episode.active());
  assert(!compact_replacement_allowed(true, decision, true, false, false));
  assert(!compact_replacement_allowed(true, decision, false, false, true));
  auto pressure = decision;
  pressure.reserve_only = false;
  pressure.severe = true;
  assert(!compact_replacement_allowed(true, pressure, false, false, false));
  episode.observe(payload.physical, pressure);
  assert(!episode.active());
  assert(expert_memory_allowance(payload.used, pressure).reclaim > 0);
  ReserveOnlyReplacement empty;
  empty.observe(0, decision);
  ExpertPayloadAccounting no_growth(empty.ceiling());
  assert(!no_growth.reserve(4096));
  assert(empty.ceiling() == 0); // Mandatory scratch never supplies payload credit.
  assert(compact_replacement_allowed(false, LinuxPressureDecision{}, false, false, false));
  auto unavailable = decision;
  unavailable.reason = PressureReason::unavailable;
  assert(!compact_replacement_allowed(true, unavailable, false, false, false));
  std::cout << "PASS owned-only frozen ceiling, actual retirement refund, no ratchet, zero "
               "deferral, pressure/transaction guards and stale native-sample rejection\n";
}
