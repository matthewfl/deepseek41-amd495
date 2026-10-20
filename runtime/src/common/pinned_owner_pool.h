#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace luce::common {
// The pool and its allocator bookkeeping live inside the locked mapping.
// The upstream is bounded: exhaustion never falls back to pageable memory.
class PinnedOwnerPool {
    class Upstream final : public std::pmr::memory_resource {
        char *base_;
        size_t size_, used_ = 0;
        std::mutex mutex_;
        void *do_allocate(size_t bytes, size_t alignment) override {
            std::lock_guard<std::mutex> lock(mutex_);
            void *p = base_ + used_;
            size_t room = size_ - used_;
            if (!std::align(alignment, bytes, p, room))
                throw std::bad_alloc();
            used_ = size_ - room + bytes;
            return p;
        }
        void do_deallocate(void *, size_t, size_t) override {}
        bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override {
            return this == &other;
        }

      public:
        Upstream(char *base, size_t size) : base_(base), size_(size) {}
        size_t used() {
            std::lock_guard<std::mutex> lock(mutex_);
            return used_;
        }
    };
    void *mapping_;
    size_t capacity_;
    Upstream upstream_;
    std::pmr::synchronized_pool_resource pool_;
    static size_t header_bytes() { return (sizeof(PinnedOwnerPool) + 4095) & ~size_t(4095); }
    PinnedOwnerPool(void *mapping, size_t capacity)
        : mapping_(mapping), capacity_(capacity),
          upstream_(static_cast<char *>(mapping) + header_bytes(), capacity - header_bytes()),
          pool_(std::pmr::pool_options{2, 1u << 20}, &upstream_) {}

  public:
    static constexpr size_t default_capacity = 16u << 20;
    static std::shared_ptr<PinnedOwnerPool> create(size_t capacity = default_capacity) {
        const size_t page = size_t(::sysconf(_SC_PAGESIZE));
        if (capacity < header_bytes() + page || capacity > default_capacity || capacity % page)
            throw std::invalid_argument("invalid pinned owner pool capacity");
        void *map =
            ::mmap(nullptr, capacity, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map == MAP_FAILED)
            throw std::runtime_error("pinned owner mmap failed");
        if (::mlock(map, capacity) != 0) {
            int error = errno;
            ::munmap(map, capacity);
            throw std::runtime_error(std::string("pinned owner mlock failed: ") +
                                     std::strerror(error));
        }
        PinnedOwnerPool *owner;
        try {
            owner = new (map) PinnedOwnerPool(map, capacity);
        } catch (...) {
            ::munlock(map, capacity);
            ::munmap(map, capacity);
            throw;
        }
        return std::shared_ptr<PinnedOwnerPool>(owner, [](PinnedOwnerPool *p) {
            void *map = p->mapping_;
            size_t size = p->capacity_;
            p->~PinnedOwnerPool();
            ::munlock(map, size);
            ::munmap(map, size);
        });
    }
    std::pmr::memory_resource *resource() { return &pool_; }
    size_t capacity() const { return capacity_; }
    bool contains(const void *p, size_t bytes = 1) const {
        const auto address = reinterpret_cast<uintptr_t>(p),
                   base = reinterpret_cast<uintptr_t>(mapping_);
        return address >= base && address - base <= capacity_ &&
               bytes <= capacity_ - (address - base);
    }
    // Physical charge is the complete locked mapping, not just live allocations.
    size_t upstream_used() { return upstream_.used(); }
};
} // namespace luce::common
