#include "common/pinned_owner_pool.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory_resource>
#include <thread>
#include <vector>

using luce::common::PinnedOwnerPool;
int main() {
    auto pool = PinnedOwnerPool::create();
    auto *resource = pool->resource();
    // Large allocations bypass synchronized_pool_resource's small-object bins.
    // Retiring a graph must make these bytes reusable within the locked arena.
    for (int iteration = 0; iteration < 32; ++iteration) {
        try {
            constexpr size_t bytes = 2u << 20;
            void *p = resource->allocate(bytes, 4096);
            assert(reinterpret_cast<uintptr_t>(p) % 4096 == 0);
            assert(pool->contains(p, bytes));
            std::memset(p, iteration, bytes);
            resource->deallocate(p, bytes, 4096);
        } catch (const std::bad_alloc &) {
            std::fprintf(stderr, "retired allocation was not reusable at iteration %d (held=%zu)\n",
                         iteration, pool->upstream_used());
            return 1;
        }
    }
    // Different large sizes exercise splitting and adjacent-span coalescing.
    std::array<void *, 3> blocks{};
    for (auto &p : blocks)
        p = resource->allocate(3u << 20, 64);
    resource->deallocate(blocks[1], 3u << 20, 64);
    resource->deallocate(blocks[0], 3u << 20, 64);
    void *joined = resource->allocate(5u << 20, 64);
    assert(pool->contains(joined, 5u << 20));
    resource->deallocate(joined, 5u << 20, 64);
    resource->deallocate(blocks[2], 3u << 20, 64);
    // Bounded exhaustion must not fall back to ordinary pageable allocation.
    bool exhausted = false;
    try {
        (void)resource->allocate(pool->capacity(), 64);
    } catch (const std::bad_alloc &) {
        exhausted = true;
    }
    assert(exhausted);
    std::vector<std::thread> workers;
    for (int i = 0; i < 3; ++i)
        workers.emplace_back([resource] {
            for (int j = 0; j < 24; ++j) {
                constexpr size_t bytes = 2u << 20;
                void *p = resource->allocate(bytes, 256);
                std::memset(p, j, bytes);
                resource->deallocate(p, bytes, 256);
            }
        });
    for (auto &worker : workers)
        worker.join();
    std::puts(
        "PASS bounded pinned metadata reuse, alignment, coalescing and concurrent retirement");
}
