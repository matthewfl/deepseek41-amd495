#pragma once
#include "linux_memory_pressure.h"
#include <cstdint>

namespace luce::common {
// A reserve-only episode may recycle its entry footprint, but never acquire
// growth credit from unused limits, pending reservations or later allocations.
class ReserveOnlyReplacement {
  bool active_ = false;
  uint64_t ceiling_ = 0, generation_ = 0;

public:
  void observe(uint64_t physical, const LinuxPressureDecision &decision, bool transition = false) {
    const bool reserve_only = !transition && decision.pause_promotions && decision.reserve_only &&
                              !blocks_admitted_maintenance(decision) &&
                              decision.reason != PressureReason::unavailable;
    if (!reserve_only) {
      if(active_ && generation_ != UINT64_MAX) ++generation_;
      active_ = false;
      ceiling_ = 0;
    } else if (!active_ && generation_ != UINT64_MAX) {
      ++generation_;
      active_ = true;
      ceiling_ = physical;
    }
  }
  void reset() {
    if(active_ && generation_ != UINT64_MAX) ++generation_;
    active_ = false;
    ceiling_ = 0;
  }
  uint64_t generation() const { return generation_; }
  bool active() const { return active_; }
  uint64_t ceiling() const { return ceiling_; }
  bool permits(uint64_t admitted) const { return !active_ || admitted <= ceiling_; }
};
inline bool compact_replacement_allowed(bool paused, const LinuxPressureDecision &decision,
                                        bool stopping, bool transition, bool poisoned) {
  if (stopping || transition || poisoned)
    return false;
  if (!paused)
    return true; // Preserve the admitted path, including fixed-budget fixtures.
  return decision.reason != PressureReason::unavailable && !blocks_admitted_maintenance(decision) &&
         decision.pause_promotions && decision.reserve_only;
}
inline bool ready_publication_allowed(uint8_t format, bool paused, bool compact_allowed,
                                      bool compact_quality_blocked) {
  return (format == 16 || format == 1) ? compact_allowed && !compact_quality_blocked : !paused;
}
} // namespace luce::common
