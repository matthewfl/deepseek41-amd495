#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstddef>
#include <cstdio>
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
    // The standard pool returns oversized allocations directly to its upstream.
    // Those allocations must be reusable too: a monotonic upstream leaks locked
    // capacity every time a large graph or routing buffer is retired.
    class Upstream final : public std::pmr::memory_resource {
        struct alignas(std::max_align_t) Block {
            size_t bytes;
            Block *next;
        };
        struct alignas(std::max_align_t) Allocation {
            void *begin;
            size_t bytes;
        };
        Block *free_;
        size_t size_, used_ = 0;
        std::mutex mutex_;
        void *do_allocate(size_t bytes, size_t alignment) override {
            std::lock_guard<std::mutex> lock(mutex_);
            bytes = std::max(bytes, size_t(1));
            alignment = std::max(alignment, alignof(Allocation));
            for (Block **link = &free_; *link; link = &(*link)->next) {
                Block *block = *link;
                if (block->bytes < sizeof(Allocation))
                    continue;
                void *payload = reinterpret_cast<char *>(block) + sizeof(Allocation);
                size_t room = block->bytes - sizeof(Allocation);
                if (!std::align(alignment, bytes, payload, room))
                    continue;
                const size_t end =
                    size_t(static_cast<char *>(payload) - reinterpret_cast<char *>(block)) + bytes;
                size_t charged = (end + alignof(Block) - 1) & ~(alignof(Block) - 1);
                const size_t remaining = block->bytes - charged;
                Block *next = block->next;
                if (remaining >= sizeof(Block)) {
                    *link = new (reinterpret_cast<char *>(block) + charged) Block{remaining, next};
                } else {
                    charged = block->bytes;
                    *link = next;
                }
                new (static_cast<char *>(payload) - sizeof(Allocation)) Allocation{block, charged};
                used_ += charged;
                return payload;
            }
            std::fprintf(stderr,
                         "[ds41-pinned-metadata] allocation denied: requested=%zu "
                         "alignment=%zu held=%zu capacity=%zu\n",
                         bytes, alignment, used_, size_);
            throw std::bad_alloc();
        }
        void do_deallocate(void *payload, size_t, size_t) override {
            if (!payload)
                return;
            const auto allocation =
                *reinterpret_cast<Allocation *>(static_cast<char *>(payload) - sizeof(Allocation));
            std::lock_guard<std::mutex> lock(mutex_);
            Block **link = &free_;
            Block *previous = nullptr;
            while (*link && reinterpret_cast<uintptr_t>(*link) <
                                reinterpret_cast<uintptr_t>(allocation.begin)) {
                previous = *link;
                link = &(*link)->next;
            }
            Block *block = new (allocation.begin) Block{allocation.bytes, *link};
            *link = block;
            if (block->next && reinterpret_cast<char *>(block) + block->bytes ==
                                   reinterpret_cast<char *>(block->next)) {
                block->bytes += block->next->bytes;
                block->next = block->next->next;
            }
            if (previous && reinterpret_cast<char *>(previous) + previous->bytes ==
                                reinterpret_cast<char *>(block)) {
                previous->bytes += block->bytes;
                previous->next = block->next;
            }
            used_ -= allocation.bytes;
        }
        bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override {
            return this == &other;
        }

      public:
        Upstream(char *base, size_t size) : free_(new (base) Block{size, nullptr}), size_(size) {}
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
          // Pool only page-sized control nodes. Larger variable-size arrays
          // must return directly to the coalescing upstream when retired:
          // standard pool bins otherwise retain multi-block, power-of-two
          // chunks for every historical graph/roster shape.
          pool_(std::pmr::pool_options{2, 4096}, &upstream_) {}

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
