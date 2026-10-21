#pragma once
#include <cstddef>
#include <stdexcept>
namespace luce::common {
// Caller supplies synchronization. Reserved admission is distinct from actual
// physical ownership; only successful allocation/free changes physical bytes.
struct ExpertPayloadAccounting {
  size_t limit, used = 0, physical = 0;
  explicit ExpertPayloadAccounting(size_t bytes) : limit(bytes) {}
  bool reserve(size_t bytes) {
    if (used > limit || bytes > limit - used)
      return false;
    used += bytes;
    return true;
  }
  void materialized(size_t bytes) {
    if (physical > used || bytes > used - physical)
      throw std::logic_error("invalid expert payload materialization");
    physical += bytes;
  }
  void retired(size_t bytes, bool was_physical) noexcept {
    used -= bytes;
    if (was_physical)
      physical -= bytes;
  }
};
} // namespace luce::common
