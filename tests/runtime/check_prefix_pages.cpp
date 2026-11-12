#include "common/concurrency/paged_kv_pool.h"
#include <cassert>
#include <memory_resource>
#include <vector>
using namespace luce::common;
static void resizing_preserves_live_prefixes() {
    PagedKvPool pool(2, 2, 4);
    PagedKvSequenceHandle a, b;
    assert(pool.acquire_reserved(1, 8, a) == PagedKvStatus::Ok);
    assert(pool.append(a, 8));
    PagedKvPrefix prefix;
    PagedKvPrefixCopy copy;
    assert(pool.retain_prefix(a, 8, prefix, copy) == PagedKvStatus::Ok);
    assert(pool.resize_physical_blocks(1) == PagedKvStatus::BlocksExhausted);
    assert(pool.physical_block_count() == 2 && prefix.valid());
    assert(pool.resize_physical_blocks(8) == PagedKvStatus::Ok);
    assert(pool.free_block_count() == 6 && prefix.valid());
    assert(pool.acquire_reserved(2, 12, b) == PagedKvStatus::Ok);
    assert(pool.restore_prefix(b, prefix, copy) == PagedKvStatus::Ok);
    PagedKvSequenceSnapshot before, after;
    assert(pool.sequence(b, before) == PagedKvStatus::Ok);
    assert(pool.release(a) == PagedKvStatus::Ok);
    prefix.reset();
    assert(pool.resize_physical_blocks(1) == PagedKvStatus::BlocksExhausted);
    assert(pool.resize_physical_blocks(16) == PagedKvStatus::Ok);
    assert(pool.sequence(b, after) == PagedKvStatus::Ok);
    assert(before.block_table == after.block_table && before.kv_seq_len == after.kv_seq_len);
    assert(pool.append(b, 4));
    // Rollback reservations are still physical owners, even when invisible in
    // the logical table. Shrinking cannot invalidate retry page addresses.
    assert(pool.rollback_append(b, 4) == PagedKvStatus::Ok);
    const auto retry_minimum = pool.minimum_physical_blocks();
    assert(retry_minimum > 1);
    assert(pool.resize_physical_blocks(retry_minimum - 1) == PagedKvStatus::BlocksExhausted);
    assert(pool.append(b, 4));
    assert(pool.release(b) == PagedKvStatus::Ok);
    assert(pool.minimum_physical_blocks() == 1);
    assert(pool.resize_physical_blocks(1) == PagedKvStatus::Ok);
    assert(pool.free_block_count() == 1);
    assert(pool.resize_physical_blocks(0) == PagedKvStatus::InvalidArgument);
    assert(pool.resize_physical_blocks(UINT32_MAX) == PagedKvStatus::InvalidArgument);
    // Repeated growth/shrink must preserve lowest-page-first allocation.
    for (uint32_t n = 2; n < 100; ++n) {
        assert(pool.resize_physical_blocks(n) == PagedKvStatus::Ok);
        assert(pool.acquire(n + 10, a) == PagedKvStatus::Ok);
        auto row = pool.append(a, 1);
        assert(row && row.first.physical_block == 0);
        assert(pool.release(a) == PagedKvStatus::Ok);
        assert(pool.resize_physical_blocks(1) == PagedKvStatus::Ok);
    }
}
static void detached_restore_does_not_consume_sequence_slots() {
    PagedKvPool pool(8,1,4);
    PagedKvSequenceHandle active;
    assert(pool.acquire_reserved(71,8,active)==PagedKvStatus::Ok);
    assert(pool.append(active,8));
    PagedKvPrefix imported;
    assert(pool.allocate_prefix(9,imported)==PagedKvStatus::Ok);
    assert(imported.valid()&&imported.tokens()==9&&imported.pages().size()==3);
    assert(pool.active_sequence_count()==1&&pool.free_block_count()==3);
    PagedKvSequenceHandle queued;
    assert(pool.acquire(72,queued)==PagedKvStatus::SequenceSlotsExhausted);
    assert(pool.allocate_prefix(1,imported)==PagedKvStatus::InvalidArgument);
    PagedKvPrefix denied;
    assert(pool.allocate_prefix(13,denied)==PagedKvStatus::BlocksExhausted);
    assert(!denied.valid()&&pool.free_block_count()==3);
    assert(pool.release(active)==PagedKvStatus::Ok);
    assert(pool.acquire_reserved(72,12,queued)==PagedKvStatus::Ok);
    PagedKvPrefixCopy copy;
    assert(pool.restore_prefix(queued,imported,copy)==PagedKvStatus::Ok);
    assert(copy.required()&&copy.source==imported.pages().back());
    PagedKvSequenceSnapshot before,after;
    assert(pool.sequence(queued,before)==PagedKvStatus::Ok);
    imported.reset(); // The admitted sequence retains its own immutable pages.
    assert(pool.sequence(queued,after)==PagedKvStatus::Ok&&before.block_table==after.block_table);
    assert(pool.release(queued)==PagedKvStatus::Ok&&pool.free_block_count()==8);
    assert(pool.allocate_prefix(0,denied)==PagedKvStatus::InvalidArgument);
    // Metadata allocation failure consumes neither pages nor a sequence slot.
    std::pmr::monotonic_buffer_resource unavailable(std::pmr::null_memory_resource());
    PagedKvPrefix no_metadata(&unavailable);
    bool failed=false;
    try{(void)pool.allocate_prefix(8,no_metadata);}catch(const std::bad_alloc&){failed=true;}
    assert(failed&&!no_metadata.valid()&&pool.free_block_count()==8);
}
int main() {
    detached_restore_does_not_consume_sequence_slots();
    resizing_preserves_live_prefixes();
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
