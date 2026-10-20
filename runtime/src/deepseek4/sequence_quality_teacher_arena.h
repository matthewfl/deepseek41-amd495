#pragma once
#include "../common/pinned_owner_pool.h"
#include <memory_resource>
namespace luce::deepseek4::sequence_quality {
// Dedicated logit slab inside the existing 16MiB locked owner mapping. The
// generic pool can round 517120-byte row allocations into large multi-block
// chunks; sixteen such independent allocations exhaust its bounded upstream.
// One oversized allocation bypasses that pooling policy. Null upstream on the
// subarena forbids hidden pageable fallback or expansion of the promise.
class PinnedTeacherArena {
  std::shared_ptr<luce::common::PinnedOwnerPool> pool_;
  void *storage_;
  std::pmr::monotonic_buffer_resource resource_;
  explicit PinnedTeacherArena(
      std::shared_ptr<luce::common::PinnedOwnerPool> pool)
      : pool_(std::move(pool)),
        storage_(pool_->resource()->allocate(teacher_capacity, alignment)),
        resource_(storage_, teacher_capacity,
                  std::pmr::null_memory_resource()) {}

public:
  static constexpr size_t teacher_capacity = 9u << 20;
  static constexpr size_t alignment = 64;
  static std::shared_ptr<PinnedTeacherArena>
  create(std::shared_ptr<luce::common::PinnedOwnerPool> pool) {
    if (!pool ||
        pool->capacity() != luce::common::PinnedOwnerPool::default_capacity)
      throw std::invalid_argument(
          "teacher requires admitted16MiB production pool");
    return std::shared_ptr<PinnedTeacherArena>(
        new PinnedTeacherArena(std::move(pool)));
  }
  ~PinnedTeacherArena() {
    pool_->resource()->deallocate(storage_, teacher_capacity, alignment);
  }
  PinnedTeacherArena(const PinnedTeacherArena &) = delete;
  PinnedTeacherArena &operator=(const PinnedTeacherArena &) = delete;
  std::pmr::memory_resource *resource() { return &resource_; }
  std::pmr::memory_resource *journal_resource() { return pool_->resource(); }
  const std::shared_ptr<luce::common::PinnedOwnerPool> &pool() const {
    return pool_;
  }
  bool contains(const void *p, size_t n) const noexcept {
    auto a = reinterpret_cast<uintptr_t>(p),
         b = reinterpret_cast<uintptr_t>(storage_);
    return a >= b && a - b <= teacher_capacity &&
           n <= teacher_capacity - (a - b);
  }
};
} // namespace luce::deepseek4::sequence_quality
