#include "common/reserve_only_replacement.h"
#include "common/expert_payload_accounting.h"
#include <cassert>
#include <iostream>
using namespace luce::common;
int main() {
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
               "deferral and pressure/transaction guards\n";
}
