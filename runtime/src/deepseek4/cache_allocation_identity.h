#pragma once
#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace luce::deepseek4 {
// Process-wide monotonic allocation identity; never permit wraparound ABA.
inline uint64_t next_cache_allocation_generation() {
  static std::atomic<uint64_t> next{1};
  uint64_t value = next.load(std::memory_order_relaxed);
  for (;;) {
    if (value == std::numeric_limits<uint64_t>::max())
      throw std::overflow_error("cache allocation generation exhausted");
    if (next.compare_exchange_weak(value, value + 1, std::memory_order_relaxed))
      return value;
  }
}
struct CacheAllocationIdentity {
  const void *owner = nullptr;
  uint64_t generation = 0;
  bool matches(const void *candidate, uint64_t allocated_generation) const {
    return owner && owner == candidate && generation &&
           generation == allocated_generation;
  }
  bool owns(const void *candidate) const { return owner && owner == candidate; }
  void clear() {
    owner = nullptr;
    generation = 0;
  }
};
template <class Range, class Retire>
inline void retire_owned_cache_graphs(Range &graphs, const void *owner,
                                      Retire retire) {
  for (auto &graph : graphs)
    if (graph.cache_identity.owns(owner))
      retire(graph);
}
} // namespace luce::deepseek4
