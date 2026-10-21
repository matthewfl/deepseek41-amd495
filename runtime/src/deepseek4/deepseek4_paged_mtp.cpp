#include "deepseek4_paged_mtp.h"
#include "deepseek4_internal.h"
#include "deepseek4_paged_prefix.h"
#include "deepseek4_page_layout.h"
#include "paged_mtp_target_memory.h"

#include <limits>
#include <stdexcept>

namespace luce::common {
namespace {
size_t checked_add(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a)
        throw std::overflow_error("paged MTP rollback size");
    return a + b;
}
void validate_rows(uint32_t rows) {
    if (!rows || rows > 5)
        throw std::invalid_argument("paged MTP requires one to five target rows");
}
} // namespace

size_t DeepSeek4PagedMtpRollback::required_bytes(
        const DeepSeek4PagedCache & cache, uint32_t max_rows) {
    validate_rows(max_rows);
    size_t bytes = deepseek4_paged_prefix_state_bytes(cache);
    for (const auto & layer : cache.layers) {
        if (!layer.ratio) continue;
        if (layer.ratio != 1 && layer.ratio != 2 && layer.ratio != 4 && layer.ratio != 128)
            throw std::invalid_argument("paged MTP unsupported compressor ratio");
        // At most ceil(rows/ratio) compressor emissions, including a burst
        // starting immediately before the next emission boundary.
        const size_t emitted = (max_rows + layer.ratio - 1) / layer.ratio;
        for (auto * plane : {layer.comp_kv, layer.index_comp_kv}) {
            if (!plane) continue;
            for (size_t i = 0; i < emitted; ++i)
                bytes = checked_add(bytes, plane->nb[1]);
        }
    }
    return paged_mtp_add(paged_mtp_snapshot_align(bytes),
        paged_mtp_multiply(max_rows - 1,
                           paged_mtp_snapshot_align(deepseek4_paged_prefix_state_bytes(cache))));
}

void DeepSeek4PagedMtpRollback::save(
        const DeepSeek4PagedCache & cache, uint32_t slot, int64_t position,
        uint32_t rows, const int32_t * private_blocks, size_t block_count,
        void * admitted_storage, size_t storage_bytes) {
    clear();
    validate_rows(rows);
    if (!admitted_storage || !private_blocks || slot >= cache.plan.slots ||
        position < 0 || uint64_t(position) + rows > cache.plan.max_ctx ||
        storage_bytes < required_bytes(cache, rows))
        throw std::invalid_argument("paged MTP rollback admission/slot bounds");
    const uint64_t last = (uint64_t(position) + rows - 1) / DS4_PAGE_TOKENS;
    if (last >= block_count)
        throw std::invalid_argument("paged MTP missing reserved target pages");
    for (uint64_t logical = uint64_t(position) / DS4_PAGE_TOKENS; logical <= last; ++logical) {
        if (private_blocks[logical] < 0 ||
            uint32_t(private_blocks[logical]) >= cache.plan.physical_blocks)
            throw std::invalid_argument("paged MTP invalid private target page");
    }
    state_bytes_ = deepseek4_paged_prefix_state_bytes(cache);
    size_t used = state_bytes_;
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        const auto & layer = cache.layers[il];
        if (!layer.ratio) continue;
        for (uint32_t t = 0; t < rows; ++t) {
            const uint64_t p = uint64_t(position) + t;
            if ((p + 1) % layer.ratio) continue;
            const size_t physical = size_t(private_blocks[p / DS4_PAGE_TOKENS]);
            const size_t row = physical * (DS4_PAGE_TOKENS / layer.ratio) +
                               (p % DS4_PAGE_TOKENS) / layer.ratio;
            for (bool index : {false, true}) {
                auto * plane = index ? layer.index_comp_kv : layer.comp_kv;
                if (!plane) continue;
                const size_t offset = row * plane->nb[1];
                if (offset > ggml_nbytes(plane) || plane->nb[1] > ggml_nbytes(plane) - offset)
                    throw std::invalid_argument("paged MTP compressed row bounds");
                rows_.push_back({il, index, offset, plane->nb[1], used, t});
                used = checked_add(used, plane->nb[1]);
            }
        }
    }
    if (used > storage_bytes)
        throw std::logic_error("paged MTP rollback plan underestimated payload");
    deepseek4_paged_prefix_save(cache, slot, admitted_storage, state_bytes_);
    for (const auto & row : rows_) {
        auto * plane = row.index ? cache.layers[row.layer].index_comp_kv :
                                  cache.layers[row.layer].comp_kv;
        ggml_backend_tensor_get(plane, static_cast<unsigned char *>(admitted_storage) + row.saved,
                                row.offset, row.bytes);
    }
    count_ = rows;
    cache_ = &cache;
    slot_ = slot;
    storage_ = admitted_storage;
}

void DeepSeek4PagedMtpRollback::restore(DeepSeek4PagedCache & cache) const {
    if (cache_ != &cache || !storage_)
        throw std::logic_error("paged MTP rollback has no matching target transaction");
    deepseek4_paged_prefix_restore(cache, slot_, storage_, state_bytes_);
    for (const auto & row : rows_) {
        auto * plane = row.index ? cache.layers[row.layer].index_comp_kv :
                                  cache.layers[row.layer].comp_kv;
        ggml_backend_tensor_set(plane, static_cast<const unsigned char *>(storage_) + row.saved,
                                row.offset, row.bytes);
    }
}
DeepSeek4PagedPrefixSnapshots DeepSeek4PagedMtpRollback::snapshots(
        const DeepSeek4PagedCache &cache, uint32_t max_rows,
        std::shared_ptr<void> owner) const {
    if (cache_ != &cache || !storage_ || max_rows < count_ || max_rows > 5 || !owner)
        throw std::invalid_argument("paged prefix snapshot ownership");
    const size_t stride = paged_mtp_snapshot_align(state_bytes_);
    const size_t bytes = paged_mtp_multiply(max_rows - 1, stride);
    auto *data = static_cast<unsigned char *>(storage_) + required_bytes(cache,max_rows) - bytes;
    return {data, nullptr, bytes, stride, state_bytes_, count_ - 1, std::move(owner)};
}
void DeepSeek4PagedMtpRollback::retain_prefix(
        DeepSeek4PagedCache &cache, uint32_t retained,
        const DeepSeek4PagedPrefixSnapshots &snapshots) const {
    if (cache_ != &cache || !storage_ || retained >= count_)
        throw std::invalid_argument("paged retained prefix bounds");
    if (!retained) { restore(cache); return; }
    if (!snapshots.owner || !snapshots.data || retained > snapshots.prefixes ||
        snapshots.stride < state_bytes_ || snapshots.state_bytes != state_bytes_ || snapshots.bytes / snapshots.stride < retained)
        throw std::invalid_argument("paged retained prefix snapshot missing");
    deepseek4_paged_prefix_restore(cache, slot_,
        snapshots.data + size_t(retained-1)*snapshots.stride, state_bytes_);
    for (const auto &row : rows_) {
        if (row.token < retained) continue;
        auto *plane = row.index ? cache.layers[row.layer].index_comp_kv
                                : cache.layers[row.layer].comp_kv;
        ggml_backend_tensor_set(plane, static_cast<unsigned char *>(storage_)+row.saved,
                                row.offset,row.bytes);
    }
}
void DeepSeek4PagedMtpRollback::clear() noexcept {
    cache_ = nullptr;
    storage_ = nullptr;
    state_bytes_ = 0;
    count_ = 0;
    rows_.clear();
}
} // namespace luce::common
