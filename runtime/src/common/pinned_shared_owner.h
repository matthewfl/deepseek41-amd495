#pragma once
#include "pinned_owner_pool.h"
#include <limits>
#include <utility>
namespace luce::common {
// allocate_shared stores a rebound allocator in its control block. Owning the
// pool here retains locked storage through object AND weak-control lifetime.
template <class T> class PinnedSharedAllocator {
  public:
    using value_type = T;
    std::shared_ptr<PinnedOwnerPool> owner;
    explicit PinnedSharedAllocator(std::shared_ptr<PinnedOwnerPool> pool)
        : owner(std::move(pool)) {}
    template <class U>
    PinnedSharedAllocator(const PinnedSharedAllocator<U> &other) : owner(other.owner) {}
    T *allocate(size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::bad_alloc();
        return static_cast<T *>(owner->resource()->allocate(count * sizeof(T), alignof(T)));
    }
    void deallocate(T *ptr, size_t count) noexcept {
        owner->resource()->deallocate(ptr, count * sizeof(T), alignof(T));
    }
    template <class U> bool operator==(const PinnedSharedAllocator<U> &other) const noexcept {
        return owner == other.owner;
    }
    template <class U> bool operator!=(const PinnedSharedAllocator<U> &other) const noexcept {
        return !(*this == other);
    }
};
template <class T, class... Args>
std::shared_ptr<T> pinned_shared_owner(const std::shared_ptr<PinnedOwnerPool> &pool,
                                       Args &&...args) {
    return std::allocate_shared<T>(PinnedSharedAllocator<T>(pool), std::forward<Args>(args)...);
}
} // namespace luce::common
