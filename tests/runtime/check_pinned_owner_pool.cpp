#include "common/pinned_owner_pool.h"
#include "deepseek4/expert_rollback.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory_resource>
#include <thread>
#include <vector>

using luce::common::PinnedOwnerPool;
// The registry's Version layout: six device addresses, a storage lease,
// codec byte and immutable evidence pointer. Exercise its production vector
// growth pattern without HIP, weights, or a running registry worker.
struct ExpertVersionShape {
    std::array<uintptr_t, 6> pointers{};
    std::shared_ptr<void> storage;
    uint8_t format = 16;
    std::optional<double> compact_error;
    const void *evidence = nullptr;
};
struct ExpertUsageShape {
    uint64_t count = 0, hot_count = 0, last_window = 0;
    double frequency = 0;
    luce::deepseek4::ExpertPromotionEvidence promotion;
};
static void check_registry_geometry() {
    auto pool = PinnedOwnerPool::create();
    auto *resource = pool->resource();
    const size_t empty = pool->upstream_used();
    size_t live = 0, peak = 0;
    {
        std::vector<std::pmr::vector<ExpertVersionShape>> tables;
        std::vector<std::pmr::vector<luce::deepseek4::ExpertRollbackHistory>> histories;
        std::vector<std::pmr::vector<uint64_t>> generations;
        std::vector<std::pmr::vector<ExpertUsageShape>> usage;
        for (int layer = 0; layer < 40; ++layer) {
            for (int kind = 0; kind < 3; ++kind) {
                tables.emplace_back(resource);
                if (kind != 1)
                    tables.back().reserve(384); // baseline/active
                for (int expert = 0; expert < 384; ++expert)
                    tables.back().push_back({}); // preferred grows naturally
            }
            histories.emplace_back(resource);
            histories.back().resize(384);
            usage.emplace_back(resource);
            usage.back().resize(384);
            generations.emplace_back(resource);
            generations.back().resize(384);
        }
        live = pool->upstream_used();
        // Successive graph/control shapes retire promptly. A standard pool
        // with a 1MiB largest bin retains oversized chunks for every size class
        // and fails at 129KiB despite less than 8MiB of truly live roster state.
        for (int cycle = 0; cycle < 3; ++cycle) {
            for (size_t kib = 1; kib <= 1024; ++kib) {
                const size_t bytes = kib * 1024;
                void *allocation = resource->allocate(bytes, 16);
                assert(pool->contains(allocation, bytes));
                peak = std::max(peak, pool->upstream_used());
                resource->deallocate(allocation, bytes, 16);
            }
            assert(pool->upstream_used() < live + (128u << 10));
        }
        // Preserve over-aligned placement and exact retirement of an array
        // matching the real failed pool's 128KiB alignment class.
        const size_t before = pool->upstream_used();
        void *aligned = resource->allocate(74112, 131072);
        assert(reinterpret_cast<uintptr_t>(aligned) % 131072 == 0);
        resource->deallocate(aligned, 74112, 131072);
        assert(pool->upstream_used() == before);
    }
    assert(pool->upstream_used() < empty + (1u << 20));
    std::printf("PASS 40 x 384 roster: live=%zu peak=%zu retired=%zu cap=%zu\n", live, peak,
                pool->upstream_used(), pool->capacity());
}
int main() {
    check_registry_geometry();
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
