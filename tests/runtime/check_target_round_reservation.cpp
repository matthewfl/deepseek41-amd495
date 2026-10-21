// Actual pool/slot ownership with tiny CPU physical-page payloads. No model.
#include "common/concurrency/seq_slot_manager.h"
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <utility>
#include <vector>
using namespace luce::common;
int main() {
    constexpr int page = 128;
    PagedKvPool pool(12, 2, page);
    SeqSlotManager slots(pool, 512);
    SamplerCfg sampler;
    sampler.temp = 0;
    std::vector<int32_t> prompt(255, 11);
    auto a = slots.admit(101, prompt, sampler);
    assert(a.status == SeqEngine::AdmitResult::Status::admitted);
    auto initial = slots.append_prefill(a.slot, 255);
    assert(initial.ok);
    slots.commit_prefill(a.slot);
    std::vector<int32_t> payload(12 * page, -1);
    for (size_t i = 0; i < initial.rows.size(); ++i) payload[initial.rows[i]] = int32_t(i);
    const auto copy_page = [&](const PagedKvPrefixCopy & copy) {
        if (copy.required()) std::copy_n(payload.begin() + copy.source * page, page,
                                        payload.begin() + copy.destination * page);
    };
    PagedKvPrefix prefix;
    PagedKvPrefixCopy capture_copy;
    assert(pool.retain_prefix(slots.slot(a.slot).handle, 255, prefix, capture_copy) == PagedKvStatus::Ok);
    copy_page(capture_copy);
    prompt.push_back(22);
    PagedKvPrefixCopy restore_copy;
    auto b = slots.admit(202, prompt, sampler, &prefix, &restore_copy);
    assert(b.status == SeqEngine::AdmitResult::Status::admitted);
    copy_page(restore_copy);
    auto suffix = slots.append_prefill(b.slot, 1);
    assert(suffix.ok);
    payload[suffix.rows[0]] = 22;
    slots.commit_prefill(b.slot);
    PagedKvSequenceSnapshot other;
    assert(pool.sequence(slots.slot(b.slot).handle, other) == PagedKvStatus::Ok);
    assert(other.block_table[0] == prefix.pages()[0]); // full page remains shared
    assert(other.block_table[1] != prefix.pages()[1]); // restored tail is private
    const auto before = payload;
    const int32_t fed[]{31, 32, 33};
    std::vector<int64_t> first_rows;
    try {
        auto round = slots.reserve_target_round(a.slot, fed, 3);
        assert(round && round.append().position == 255 && round.append().count == 3);
        assert(round.block_table().size() == 4);
        assert(round.block_table()[0] == int32_t(other.block_table[0]));
        assert(round.block_table()[1] != int32_t(other.block_table[1]));
        assert(round.block_table()[2] != int32_t(other.block_table[1]));
        assert(pool.write_range_is_private(slots.slot(a.slot).handle, 255, 3));
        assert(!pool.write_range_is_private(slots.slot(a.slot).handle, 0, 1));
        first_rows = round.append().physical_rows;
        for (int i = 0; i < 3; ++i) payload[first_rows[i]] = fed[i];
        throw std::runtime_error("target graph failure");
    } catch (const std::runtime_error &) {}
    assert(slots.slot(a.slot).cur_pos == 255 && slots.slot(a.slot).staged_tokens.empty());
    PagedKvSequenceSnapshot rolled;
    assert(pool.sequence(slots.slot(a.slot).handle, rolled) == PagedKvStatus::Ok && rolled.kv_seq_len == 255);
    for (auto block : other.block_table)
        assert(std::equal(payload.begin() + block * page, payload.begin() + (block + 1) * page,
                          before.begin() + block * page));
    for (auto block : prefix.pages())
        assert(std::equal(payload.begin() + block * page, payload.begin() + (block + 1) * page,
                          before.begin() + block * page));
    auto retry = slots.reserve_target_round(a.slot, fed, 3);
    assert(retry && retry.append().physical_rows == first_rows);
    auto moved = std::move(retry);
    assert(!retry && moved.commit());
    assert(slots.slot(a.slot).cur_pos == 258 && slots.slot(a.slot).staged_tokens.empty());
    for (int accepted : {0, 1, 2}) {
        const int position = slots.slot(a.slot).cur_pos;
        auto partial = slots.reserve_target_round(a.slot, fed, 3);
        assert(partial && !partial.commit(4));
        assert(partial.commit(accepted));
        assert(slots.slot(a.slot).cur_pos == position + accepted);
        PagedKvSequenceSnapshot current;
        assert(pool.sequence(slots.slot(a.slot).handle, current) == PagedKvStatus::Ok);
        assert(current.kv_seq_len == uint32_t(position + accepted));
        assert(slots.slot(a.slot).staged_tokens.empty());
    }
    assert(!slots.reserve_target_round(a.slot, fed, 6));
    auto stale = slots.reserve_target_round(a.slot, fed, 1);
    assert(stale);
    slots.retire(a.slot);
    auto replacement = slots.admit(303, {44}, sampler);
    assert(replacement.status == SeqEngine::AdmitResult::Status::admitted);
    assert(!stale.commit() && !stale.rollback()); // cannot mutate a reused slot
    assert(slots.slot(replacement.slot).cur_pos == 0);
}
