#include "paged_kv_pool.h"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace luce::common {

const char * paged_kv_status_string(PagedKvStatus status) {
    switch (status) {
        case PagedKvStatus::Ok:
            return "ok";
        case PagedKvStatus::InvalidArgument:
            return "invalid argument";
        case PagedKvStatus::DuplicateRequest:
            return "duplicate request";
        case PagedKvStatus::SequenceSlotsExhausted:
            return "sequence slots exhausted";
        case PagedKvStatus::BlocksExhausted:
            return "physical blocks exhausted";
        case PagedKvStatus::StaleHandle:
            return "stale sequence handle";
    }
    return "unknown paged KV status";
}

uint32_t PagedKvPool::take_lowest(std::vector<uint32_t> & free_list) {
    const uint32_t index = free_list.front();
    std::pop_heap(free_list.begin(), free_list.end(), std::greater<>());
    free_list.pop_back();
    return index;
}

void PagedKvPool::give_back(std::vector<uint32_t> & free_list,
                            uint32_t index) {
    free_list.push_back(index);
    std::push_heap(free_list.begin(), free_list.end(), std::greater<>());
}

void PagedKvPool::refill(std::vector<uint32_t> & free_list, uint32_t count) {
    // Ascending order is already a valid min-heap, so the refilled list needs
    // no heapify pass.
    free_list.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        free_list[i] = i;
    }
}

PagedKvPool::PagedKvPool(uint32_t physical_block_count,
                         uint32_t max_sequences,
                         uint32_t block_size,std::pmr::memory_resource *resource)
    : block_size_(block_size),
      physical_block_count_(physical_block_count),references_(resource) {
    const uint64_t token_capacity =
        static_cast<uint64_t>(physical_block_count) * block_size;
    if (physical_block_count == 0 || max_sequences == 0 || block_size == 0 ||
        token_capacity > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("invalid paged KV pool dimensions");
    }

    lifetime_=std::allocate_shared<uint64_t>(std::pmr::polymorphic_allocator<uint64_t>(resource),epoch_);
    sequences_.resize(max_sequences);
    references_.resize(physical_block_count,0);
    refill(free_sequence_slots_, max_sequences);
    refill(free_blocks_, physical_block_count);
}

uint32_t PagedKvPool::minimum_physical_blocks() const noexcept {
    for (size_t i = references_.size(); i > 0; --i)
        if (references_[i - 1]) return static_cast<uint32_t>(i);
    return 1;
}

PagedKvStatus PagedKvPool::resize_physical_blocks(uint32_t blocks) {
    if (!blocks || uint64_t(blocks) * block_size_ > UINT32_MAX)
        return PagedKvStatus::InvalidArgument;
    if (blocks == physical_block_count_) return PagedKvStatus::Ok;
    if (blocks < minimum_physical_blocks()) return PagedKvStatus::BlocksExhausted;

    // Preflight every allocation before changing any logical ownership. In
    // particular a failed metadata allocation leaves existing leases valid.
    std::vector<uint32_t> free;
    free.reserve(blocks);
    for (uint32_t i = 0; i < blocks; ++i)
        if (i >= references_.size() || !references_[i]) free.push_back(i);
    references_.resize(blocks, 0);
    free_blocks_.swap(free); // ascending order is already a min-heap
    physical_block_count_ = blocks;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvPool::acquire(PagedKvRequestId request_id,
                                   PagedKvSequenceHandle & out_handle) {
    return acquire_reserved(request_id, 0, out_handle);
}

PagedKvStatus PagedKvPool::acquire_reserved(
        PagedKvRequestId request_id, uint32_t token_capacity,
        PagedKvSequenceHandle & out_handle) {
    if (request_to_slot_.find(request_id) != request_to_slot_.end()) {
        return PagedKvStatus::DuplicateRequest;
    }
    if (free_sequence_slots_.empty()) {
        return PagedKvStatus::SequenceSlotsExhausted;
    }

    const uint32_t reserve_blocks = blocks_for_tokens(token_capacity);
    if (reserve_blocks > free_blocks_.size()) {
        return PagedKvStatus::BlocksExhausted;
    }

    const uint32_t slot = take_lowest(free_sequence_slots_);
    SequenceState & sequence = sequences_[slot];
    uint64_t generation = sequence.generation + 1;
    if (generation == 0) generation = 1;

    // release(), reset(), and construction leave every free slot empty;
    // acquire only installs its new identity.
    sequence.request_id = request_id;
    sequence.generation = generation;
    sequence.active = true;
    take_reserved_blocks(sequence, reserve_blocks);
    request_to_slot_.emplace(request_id, slot);

    out_handle = {slot, generation};
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvPool::reserve_capacity(
        PagedKvSequenceHandle handle, uint32_t token_capacity) {
    const PagedKvStatus status = validate(handle);
    if (status != PagedKvStatus::Ok) return status;

    SequenceState & sequence = sequences_[handle.slot];
    const uint32_t target_blocks = blocks_for_tokens(token_capacity);
    const uint64_t owned_blocks =
        (uint64_t)sequence.block_table.size() +
        sequence.retry_blocks.size() +
        sequence.reserved_blocks.size();
    if (target_blocks <= owned_blocks) return PagedKvStatus::Ok;

    const uint32_t additional_blocks =
        target_blocks - static_cast<uint32_t>(owned_blocks);
    if (additional_blocks > free_blocks_.size()) {
        return PagedKvStatus::BlocksExhausted;
    }
    take_reserved_blocks(sequence, additional_blocks);
    return PagedKvStatus::Ok;
}

PagedKvAppendResult PagedKvPool::append(PagedKvSequenceHandle handle,
                                        uint32_t token_count,
                                        bool only_first_last_slots) {
    PagedKvAppendResult result;
    result.status = validate(handle);
    if (result.status != PagedKvStatus::Ok || token_count == 0) {
        return result;
    }
    SequenceState & sequence = sequences_[handle.slot];
    if (token_count > std::numeric_limits<uint32_t>::max() -
                          sequence.kv_seq_len) {
        result.status = PagedKvStatus::InvalidArgument;
        return result;
    }

    const uint32_t old_kv_seq_len = sequence.kv_seq_len;
    const uint32_t new_kv_seq_len = old_kv_seq_len + token_count;
    // All allocations needed by a later rollback must precede mutation.
    // A target-round lease can then retire without allocating during unwind.
    sequence.retry_blocks.reserve(blocks_for_tokens(new_kv_seq_len));
    if (!only_first_last_slots) result.write_slots.reserve(token_count);
    result.status =
        extend_block_table(sequence, blocks_for_tokens(new_kv_seq_len));
    if (result.status != PagedKvStatus::Ok) return result;

    const auto make_slot = [&](uint32_t logical_position) {
        const uint32_t logical_block = logical_position / block_size_;
        const uint32_t block_offset = logical_position % block_size_;
        const uint32_t physical_block = sequence.block_table[logical_block];
        return PagedKvWriteSlot{
            logical_position,
            physical_block,
            block_offset,
            static_cast<uint64_t>(physical_block) * block_size_ + block_offset,
        };
    };

    result.token_count = token_count;
    if (only_first_last_slots) {
        result.first = make_slot(old_kv_seq_len);
        result.last = make_slot(new_kv_seq_len - 1);
    } else {
        result.write_slots.reserve(token_count);
        for (uint32_t i = 0; i < token_count; ++i) {
            result.write_slots.push_back(make_slot(old_kv_seq_len + i));
        }
    }

    sequence.kv_seq_len = new_kv_seq_len;
    return result;
}

bool PagedKvPool::write_range_is_private(PagedKvSequenceHandle handle,
                                         uint32_t first, uint32_t count) const {
    if (validate(handle) != PagedKvStatus::Ok || !count) return false;
    const auto & sequence = sequences_[handle.slot];
    if (first < sequence.immutable_tokens || first > sequence.kv_seq_len ||
        count > sequence.kv_seq_len - first) return false;
    const uint32_t last = (first + count - 1) / block_size_;
    for (uint32_t logical = first / block_size_; logical <= last; ++logical)
        if (references_[sequence.block_table[logical]] != 1) return false;
    return true;
}

PagedKvStatus PagedKvPool::rollback_append(
        PagedKvSequenceHandle handle, uint32_t token_count) {
    const PagedKvStatus status = validate(handle);
    if (status != PagedKvStatus::Ok) return status;

    SequenceState & sequence = sequences_[handle.slot];
    if (token_count > sequence.kv_seq_len) {
        return PagedKvStatus::InvalidArgument;
    }
    const uint32_t restored_length = sequence.kv_seq_len - token_count;
    if(restored_length<sequence.immutable_tokens)return PagedKvStatus::InvalidArgument;
    const uint32_t restored_blocks = blocks_for_tokens(restored_length);
    while (sequence.block_table.size() > restored_blocks) {
        const uint32_t block = sequence.block_table.back();
        sequence.block_table.pop_back();
        sequence.retry_blocks.push_back(block);
    }
    sequence.kv_seq_len = restored_length;
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvPool::clear(PagedKvSequenceHandle handle) {
    const PagedKvStatus status = validate(handle);
    if (status != PagedKvStatus::Ok) return status;
    SequenceState & sequence = sequences_[handle.slot];
    for (uint32_t block : sequence.block_table) release_block(block);
    for (uint32_t block : sequence.reserved_blocks) release_block(block);
    for (uint32_t block : sequence.retry_blocks) release_block(block);
    sequence.kv_seq_len = 0;
    sequence.immutable_tokens = 0;
    sequence.block_table.clear();
    sequence.reserved_blocks.clear();
    sequence.retry_blocks.clear();
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvPool::release(PagedKvSequenceHandle handle) {
    const PagedKvStatus status = clear(handle);
    if (status != PagedKvStatus::Ok) return status;
    SequenceState & sequence = sequences_[handle.slot];
    request_to_slot_.erase(sequence.request_id);
    sequence.request_id = 0;
    sequence.active = false;
    give_back(free_sequence_slots_, handle.slot);
    return PagedKvStatus::Ok;
}


void PagedKvPool::reset() {
    if(++epoch_==0)++epoch_;
    *lifetime_=epoch_;
    std::fill(references_.begin(),references_.end(),0);
    request_to_slot_.clear();

    for (SequenceState & sequence : sequences_) {
        sequence.request_id = 0;
        sequence.kv_seq_len = 0;
        sequence.immutable_tokens = 0;
        sequence.active = false;
        sequence.block_table.clear();
        sequence.reserved_blocks.clear();
        sequence.retry_blocks.clear();
    }
    refill(free_sequence_slots_, static_cast<uint32_t>(sequences_.size()));
    refill(free_blocks_, physical_block_count_);
}

PagedKvStatus PagedKvPool::sequence(
    PagedKvSequenceHandle handle,
    PagedKvSequenceSnapshot & out_sequence) const {
    const PagedKvStatus status = validate(handle);
    if (status != PagedKvStatus::Ok) return status;

    const SequenceState & sequence = sequences_[handle.slot];
    PagedKvSequenceSnapshot snapshot;
    snapshot.kv_seq_len = sequence.kv_seq_len;
    snapshot.block_table = sequence.block_table;
    snapshot.reserved_block_count =
        static_cast<uint32_t>(
            sequence.retry_blocks.size() + sequence.reserved_blocks.size());
    out_sequence = std::move(snapshot);
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvPool::owned_block_count(
        PagedKvSequenceHandle handle, uint32_t & out_count) const {
    const PagedKvStatus status = validate(handle);
    if (status != PagedKvStatus::Ok) return status;

    const SequenceState & sequence = sequences_[handle.slot];
    out_count = static_cast<uint32_t>(
        sequence.block_table.size() + sequence.retry_blocks.size() +
        sequence.reserved_blocks.size());
    return PagedKvStatus::Ok;
}

uint32_t PagedKvPool::blocks_for_tokens(uint32_t token_count) const {
    if (token_count == 0) return 0;
    return 1 + (token_count - 1) / block_size_;
}

PagedKvStatus PagedKvPool::validate(PagedKvSequenceHandle handle) const {
    if (handle.slot >= sequences_.size()) {
        return PagedKvStatus::StaleHandle;
    }
    const SequenceState & sequence = sequences_[handle.slot];
    if (!sequence.active || sequence.generation != handle.generation) {
        return PagedKvStatus::StaleHandle;
    }
    return PagedKvStatus::Ok;
}

PagedKvStatus PagedKvPool::extend_block_table(SequenceState & sequence,
                                              uint32_t required_blocks) {
    const uint32_t current_blocks =
        static_cast<uint32_t>(sequence.block_table.size());
    if (required_blocks <= current_blocks) return PagedKvStatus::Ok;

    const uint32_t additional_blocks = required_blocks - current_blocks;
    const uint64_t available_blocks =
        (uint64_t)sequence.retry_blocks.size() +
        sequence.reserved_blocks.size() + free_blocks_.size();
    if (additional_blocks > available_blocks) {
        return PagedKvStatus::BlocksExhausted;
    }

    sequence.block_table.reserve(required_blocks);
    for (uint32_t i = 0; i < additional_blocks; ++i) {
        if (!sequence.retry_blocks.empty()) {
            sequence.block_table.push_back(sequence.retry_blocks.back());
            sequence.retry_blocks.pop_back();
        } else {
            std::vector<uint32_t> & source = sequence.reserved_blocks.empty()
                ? free_blocks_ : sequence.reserved_blocks;
            sequence.block_table.push_back(sequence.reserved_blocks.empty()?take_block():take_lowest(source));
        }
    }
    return PagedKvStatus::Ok;
}

void PagedKvPool::take_reserved_blocks(SequenceState & sequence,
                                       uint32_t additional_blocks) {
    sequence.reserved_blocks.reserve(
        sequence.reserved_blocks.size() + additional_blocks);
    for (uint32_t i = 0; i < additional_blocks; ++i) {
        give_back(sequence.reserved_blocks, take_block());
    }
}

uint32_t PagedKvPool::take_block() {
    const auto block = take_lowest(free_blocks_);
    references_[block] = 1;
    return block;
}
void PagedKvPool::release_block(uint32_t block) noexcept {
    if (--references_[block] == 0)
        give_back(free_blocks_, block);
}
PagedKvPool::~PagedKvPool(){*lifetime_=0;}
PagedKvPrefix::~PagedKvPrefix() { reset(); }
void PagedKvPrefix::reset() noexcept {
    auto lifetime=lifetime_.lock();
    if(pool_&&lifetime&&*lifetime)pool_->release_prefix(*this);
    else{pool_=nullptr;tokens_=0;pages_.clear();lifetime_.reset();}
}
bool PagedKvPrefix::valid() const noexcept {
    auto lifetime=lifetime_.lock();
    return pool_&&lifetime&&*lifetime==epoch_;
}
void PagedKvPool::release_prefix(PagedKvPrefix &prefix) noexcept {
    if (prefix.pool_ == this && prefix.epoch_ == epoch_)
        for (auto block : prefix.pages_)
            release_block(block);
    prefix.pool_ = nullptr;
    prefix.lifetime_.reset();
    prefix.tokens_ = 0;
    prefix.pages_.clear();
}
PagedKvStatus PagedKvPool::allocate_prefix(uint32_t tokens,PagedKvPrefix &prefix) {
    if(!tokens || prefix.pool_)return PagedKvStatus::InvalidArgument;
    const uint32_t count=blocks_for_tokens(tokens);
    if(count>free_blocks_.size())return PagedKvStatus::BlocksExhausted;
    prefix.pages_.reserve(count); // All throwing work precedes page ownership.
    for(uint32_t i=0;i<count;++i)prefix.pages_.push_back(take_block());
    prefix.pool_=this;
    prefix.lifetime_=lifetime_;
    prefix.epoch_=epoch_;
    prefix.tokens_=tokens;
    return PagedKvStatus::Ok;
}
PagedKvStatus PagedKvPool::retain_prefix(PagedKvSequenceHandle handle, uint32_t tokens,
                                         PagedKvPrefix &prefix, PagedKvPrefixCopy &copy) {
    auto status = validate(handle);
    if (status != PagedKvStatus::Ok)
        return status;
    if (prefix.pool_ || !tokens || tokens > sequences_[handle.slot].kv_seq_len)
        return PagedKvStatus::InvalidArgument;
    const uint32_t full = tokens / block_size_, count = blocks_for_tokens(tokens);
    if (count > full && free_blocks_.empty())
        return PagedKvStatus::BlocksExhausted;
    prefix.pages_.reserve(count); // Throwing work precedes mutation.
    auto &source = sequences_[handle.slot];
    for (uint32_t i = 0; i < full; ++i)
        if (references_[source.block_table[i]] == UINT32_MAX)
            return PagedKvStatus::InvalidArgument;
    copy = {};
    for (uint32_t i = 0; i < full; ++i) {
        auto block = source.block_table[i];
        ++references_[block];
        prefix.pages_.push_back(block);
    }
    if (count > full) {
        copy = {source.block_table[full], take_block()};
        prefix.pages_.push_back(copy.destination);
    }
    source.immutable_tokens = std::max(source.immutable_tokens, full * block_size_);
    prefix.pool_ = this;
    prefix.lifetime_=lifetime_;
    prefix.epoch_ = epoch_;
    prefix.tokens_ = tokens;
    return PagedKvStatus::Ok;
}
PagedKvStatus PagedKvPool::restore_prefix(PagedKvSequenceHandle handle, const PagedKvPrefix &prefix,
                                          PagedKvPrefixCopy &copy,
                                          bool reservation_includes_prefix) {
    auto status = validate(handle);
    if (status != PagedKvStatus::Ok)
        return status;
    auto &target = sequences_[handle.slot];
    if (!prefix.valid() || prefix.pool_ != this || target.kv_seq_len ||
        !target.block_table.empty() || !target.retry_blocks.empty())
        return PagedKvStatus::InvalidArgument;
    const uint32_t full = prefix.tokens_ / block_size_, count = blocks_for_tokens(prefix.tokens_);
    if (count > full && target.reserved_blocks.empty() && free_blocks_.empty())
        return PagedKvStatus::BlocksExhausted;
    target.block_table.reserve(count);
    for (uint32_t i = 0; i < full; ++i)
        if (references_[prefix.pages_[i]] == UINT32_MAX)
            return PagedKvStatus::InvalidArgument;
    copy = {};
    for (uint32_t i = 0; i < full; ++i) {
        ++references_[prefix.pages_[i]];
        target.block_table.push_back(prefix.pages_[i]);
    }
    if (count > full) {
        const auto block =
            target.reserved_blocks.empty() ? take_block() : take_lowest(target.reserved_blocks);
        target.block_table.push_back(block);
        copy = {prefix.pages_[full], block};
    }
    // The cold-admission reservation already covered this immutable prefix.
    // Return redundant private pages while preserving suffix headroom.
    for (uint32_t i = 0; reservation_includes_prefix && i < full && !target.reserved_blocks.empty();
         ++i)
        release_block(take_lowest(target.reserved_blocks));
    target.kv_seq_len = prefix.tokens_;
    target.immutable_tokens = full * block_size_;
    return PagedKvStatus::Ok;
}

}  // namespace luce::common
