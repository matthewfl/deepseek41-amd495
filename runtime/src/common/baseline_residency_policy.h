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
struct BaselineExecutionAdmission {
  uint64_t execution_capacity = 0;
  BaselineStartupAdmission baseline;
};
// Fixed mandatory owners include the host guard, but exclude both execution
// and experts. Execution's floor is a producer-derived working bound; only its
// reproducible cache surplus may compete with complete baseline residency.
// Subtraction after each check avoids overflow even for invalid input sizes.
inline BaselineExecutionAdmission admit_baseline_execution_startup(
    uint64_t available, uint64_t fixed_mandatory, uint64_t baseline,
    uint64_t minimum_expert_working_set, uint64_t execution_floor,
    uint64_t preferred_execution_capacity) {
  if (!baseline || minimum_expert_working_set > baseline ||
      preferred_execution_capacity < execution_floor || available < fixed_mandatory)
    throw std::runtime_error("invalid or insufficient startup memory geometry");
  const uint64_t flexible = available - fixed_mandatory;
  if (flexible < execution_floor ||
      flexible - execution_floor < minimum_expert_working_set)
    throw std::runtime_error(
        "mandatory nonexpert/execution/host guards plus minimum expert working set do not fit");
  if (flexible - execution_floor >= baseline) {
    // Preserve all experts before admitting optional graph-cache capacity.
    return {std::min(preferred_execution_capacity, flexible - baseline), {baseline, false}};
  }
  return {execution_floor, {flexible - execution_floor, true}};
}
// Mandatory includes non-expert weights, control, execution and the host guard.
// At least one complete layer remains serviceable, including a bulk routed op.
inline BaselineStartupAdmission admit_baseline_startup(uint64_t available, uint64_t mandatory,
                                                       uint64_t baseline,
                                                       uint64_t minimum_working_set) {
  return admit_baseline_execution_startup(available, mandatory, baseline,
                                           minimum_working_set, 0, 0).baseline;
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
