#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
namespace luce::common {
struct BaselineStartupAdmission {
  uint64_t resident_limit = 0;
  bool partial = false;
};
// Mandatory includes non-expert weights, control, execution and the host guard.
// At least one complete layer remains serviceable, including a bulk routed op.
inline BaselineStartupAdmission admit_baseline_startup(uint64_t available, uint64_t mandatory,
                                                       uint64_t baseline,
                                                       uint64_t minimum_working_set) {
  if (!baseline || minimum_working_set > baseline || available < mandatory ||
      available - mandatory < minimum_working_set)
    throw std::runtime_error(
        "mandatory nonexpert/execution/host guards plus minimum expert working set do not fit");
  const uint64_t limit = std::min(baseline, available - mandatory);
  return {limit, limit < baseline};
}
struct BaselineVictim {
  size_t index = 0;
  double frequency = 0;
  uint64_t last = 0;
  bool resident = false, requested = false, leased = false;
};
inline bool baseline_victim_eligible(const BaselineVictim &v) {
  return v.resident && !v.requested && !v.leased;
}
inline bool baseline_victim_before(const BaselineVictim &a, const BaselineVictim &b) {
  return a.frequency < b.frequency || (a.frequency == b.frequency && a.last < b.last);
}
} // namespace luce::common
