#include "common/concurrency/paged_kv_pool.h"
#include <cassert>
#include <memory_resource>
#include <vector>
using namespace luce::common;
int main() {
    std::byte arena[4096];
    std::pmr::monotonic_buffer_resource resource(arena, sizeof(arena),
                                                 std::pmr::null_memory_resource());
    PagedKvPool pool(16, 3, 4, &resource);
    std::vector<int> kv(64, -1);
    auto copy = [&](PagedKvPrefixCopy plan) {
        if (plan.required())
            for (int j = 0; j < 4; ++j)
                kv[plan.destination * 4 + j] = kv[plan.source * 4 + j];
    };
    PagedKvSequenceHandle first;
    assert(pool.acquire_reserved(1, 12, first) == PagedKvStatus::Ok);
    auto initial = pool.append(first, 6);
    for (auto row : initial.write_slots)
        kv[row.physical_token_index] = 100 + row.logical_position;
    PagedKvPrefix prefix(&resource);
    PagedKvPrefixCopy capture;
    assert(pool.retain_prefix(first, 6, prefix, capture) == PagedKvStatus::Ok);
    assert(capture.required() && capture.source != capture.destination &&
           prefix.pages().size() == 2);
    copy(capture);
    // Original continuation cannot mutate the retained partial page.
    auto next = pool.append(first, 1);
    kv[next.write_slots[0].physical_token_index] = 999;
    assert(kv[prefix.pages()[1] * 4 + 2] == -1);
    assert(pool.rollback_append(first, 4) == PagedKvStatus::InvalidArgument);
    PagedKvSequenceHandle second, third;
    assert(pool.acquire_reserved(2, 12, second) == PagedKvStatus::Ok);
    assert(pool.acquire_reserved(3, 12, third) == PagedKvStatus::Ok);
    PagedKvPrefixCopy a, b;
    assert(pool.restore_prefix(second, prefix, a) == PagedKvStatus::Ok);
    copy(a);
    assert(pool.restore_prefix(third, prefix, b) == PagedKvStatus::Ok);
    copy(b);
    assert(a.destination != b.destination && a.destination != capture.destination);
    PagedKvSequenceSnapshot snap_a, snap_b;
    assert(pool.sequence(second, snap_a) == PagedKvStatus::Ok);
    assert(pool.sequence(third, snap_b) == PagedKvStatus::Ok);
    assert(snap_a.block_table[0] == snap_b.block_table[0]);
    auto append_a = pool.append(second, 1), append_b = pool.append(third, 1);
    kv[append_a.write_slots[0].physical_token_index] = 222;
    kv[append_b.write_slots[0].physical_token_index] = 333;
    for (auto handle : {second, third}) {
        PagedKvSequenceSnapshot snapshot;
        assert(pool.sequence(handle, snapshot) == PagedKvStatus::Ok);
        for (int j = 0; j < 6; ++j)
            assert(kv[snapshot.block_table[j / 4] * 4 + j % 4] == 100 + j);
    }
    // LRU eviction of the checkpoint cannot release pages held by inference.
    prefix.reset();
    assert(!prefix.valid());
    assert(pool.release(first) == PagedKvStatus::Ok);
    assert(pool.release(second) == PagedKvStatus::Ok);
    assert(pool.sequence(third, snap_b) == PagedKvStatus::Ok);
    assert(kv[snap_b.block_table[0] * 4] == 100);
    assert(pool.release(third) == PagedKvStatus::Ok);
    assert(pool.free_block_count() == 16);
    // Aligned prefixes share every page and require no payload copy.
    assert(pool.acquire(4, first) == PagedKvStatus::Ok);
    assert(pool.append(first, 8));
    PagedKvPrefix aligned(&resource);
    assert(pool.retain_prefix(first, 8, aligned, capture) == PagedKvStatus::Ok);
    assert(!capture.required());
    pool.reset();
    assert(!aligned.valid());
    aligned.reset();
    assert(pool.free_block_count() == 16);
    // A leaked control object cannot call through a dangling pool pointer.
    // Default metadata allocator outlives both objects in this misuse case.
    PagedKvPrefix orphan;
    {
        PagedKvPool temporary(4,1,4);
        PagedKvSequenceHandle handle;
        assert(temporary.acquire(9,handle)==PagedKvStatus::Ok);
        assert(temporary.append(handle,4));
        assert(temporary.retain_prefix(handle,4,orphan,capture)==PagedKvStatus::Ok);
    }
    assert(!orphan.valid());orphan.reset();
}
