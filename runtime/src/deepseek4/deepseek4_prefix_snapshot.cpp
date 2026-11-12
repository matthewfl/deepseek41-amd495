#include "deepseek4_prefix_snapshot.h"
#include "deepseek4_internal.h"
#include "deepseek4_paged_prefix.h"
#include "deepseek4_page_layout.h"
#include "common/concurrency/seq_slot_manager.h"
#include <array>
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace luce::common {
namespace {
constexpr const char *meta_name = "ds41.prefix.v1.meta";
constexpr const char *rolling_name = "ds41.prefix.v1.rolling";
constexpr const char *chunks_name = "ds41.prefix.v1.chunks";
constexpr const char *features_name = "ds41.prefix.v1.features";
constexpr uint32_t chunk_tokens = 512;
constexpr size_t chunk_pages = chunk_tokens / DS4_PAGE_TOKENS;
static_assert(chunk_tokens % DS4_PAGE_TOKENS == 0);
using Header = std::array<int64_t, 9>;
uint64_t geometry_id(const DeepSeek4PagedCache &cache) {
    uint64_t hash = 14695981039346656037ull;
    const auto mix = [&](uint64_t value) {
        for (int byte = 0; byte < 8; ++byte) {
            hash ^= uint8_t(value >> (byte * 8));
            hash *= 1099511628211ull;
        }
    };
    mix(DS4_PAGE_TOKENS);
    mix(cache.layers.size());
    for (const auto &layer : cache.layers) {
        mix(layer.ratio);
        size_t role = 0;
        for (auto *plane : {layer.raw_kv, layer.comp_kv, layer.index_comp_kv,
                layer.attn_compressor.state_kv, layer.attn_compressor.state_score,
                layer.indexer_compressor.state_kv, layer.indexer_compressor.state_score}) {
            mix(role); mix(plane != nullptr);
            if (plane) {
                mix(plane->type); mix(plane->ne[0]); mix(plane->nb[1]);
                // Compressed row capacity changes on physical KV growth.
                // Rolling-state row geometry is fixed and part of the codec.
                if (role != 1 && role != 2) mix(plane->ne[1]);
            }
            ++role;
        }
    }
    return hash;
}
Header make_header(const DeepSeek4PagedCache &cache, uint32_t tokens,
                   const DeepSeek4PagedTargetFeatures &features) {
    if (!tokens || tokens > cache.plan.max_ctx)
        throw std::invalid_argument("snapshot context bounds");
    if (features.rows) {
        if (!features.owner || !features.data || !features.columns ||
            features.rows > tokens || features.first_position < 0 ||
            uint64_t(features.first_position) != uint64_t(tokens) - features.rows ||
            features.columns > uint64_t(INT64_MAX)/sizeof(float) ||
            features.rows > uint64_t(INT64_MAX)/sizeof(float)/features.columns)
            throw std::invalid_argument("snapshot feature tail bounds");
    } else if (features.owner || features.data || features.columns || features.first_position) {
        throw std::invalid_argument("snapshot has incomplete feature metadata");
    }
    const auto state_bytes = deepseek4_paged_prefix_state_bytes(cache);
    const auto chunk_bytes = deepseek4_paged_prefix_chunk_bytes(cache);
    if (state_bytes > uint64_t(INT64_MAX) || chunk_bytes > uint64_t(INT64_MAX))
        throw std::overflow_error("snapshot payload dimensions");
    return {1, tokens, chunk_tokens, int64_t(state_bytes), int64_t(chunk_bytes),
            features.first_position, int64_t(features.rows), int64_t(features.columns),
            int64_t(geometry_id(cache))};
}
bool host_tensor(const ggml_tensor *tensor, ggml_type type, int64_t columns, int64_t rows) {
    return tensor && tensor->type == type && tensor->ne[0] == columns &&
        tensor->ne[1] == rows && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
        tensor->buffer && tensor->data && ggml_backend_buffer_is_host(tensor->buffer) &&
        ggml_is_contiguous(tensor);
}
}
void define_deepseek4_prefix_snapshot(ggml_context *ctx,
        const DeepSeek4PagedCache &cache, uint32_t tokens,
        const DeepSeek4PagedTargetFeatures &features) {
    if (!ctx || ggml_get_first_tensor(ctx))
        throw std::invalid_argument("snapshot descriptors require an empty context");
    const auto header = make_header(cache, tokens, features);
    ggml_set_name(ggml_new_tensor_1d(ctx, GGML_TYPE_I64, header.size()), meta_name);
    ggml_set_name(ggml_new_tensor_1d(ctx, GGML_TYPE_I8, header[3]), rolling_name);
    ggml_set_name(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, header[4],
        (uint64_t(tokens) + chunk_tokens - 1) / chunk_tokens), chunks_name);
    if (features.rows)
        ggml_set_name(ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
            features.columns, features.rows), features_name);
}
bool inspect_deepseek4_prefix_snapshot(ggml_context *ctx,
        const DeepSeek4PagedCache &cache, uint32_t tokens,
        size_t expected_columns, size_t maximum_rows,
        DeepSeek4PrefixSnapshotView &out, std::string &error) {
    out = {};
    const auto fail = [&](const char *why) { error = why; return false; };
    if (!ctx || !tokens || tokens > cache.plan.max_ctx)
        return fail("snapshot context bounds");
    auto *meta = ggml_get_tensor(ctx, meta_name);
    if (!host_tensor(meta, GGML_TYPE_I64, 9, 1))
        return fail("snapshot metadata tensor");
    Header header;
    std::memcpy(header.data(), meta->data, sizeof(header));
    if (header[0] != 1 || header[1] != tokens || header[2] != chunk_tokens ||
        header[3] != int64_t(deepseek4_paged_prefix_state_bytes(cache)) ||
        header[4] != int64_t(deepseek4_paged_prefix_chunk_bytes(cache)) ||
        uint64_t(header[8]) != geometry_id(cache))
        return fail("snapshot schema or geometry mismatch");
    if (header[5] < 0 || header[6] < 0 || header[7] < 0)
        return fail("negative snapshot feature metadata");
    const size_t rows = size_t(header[6]), columns = size_t(header[7]);
    if (rows) {
        if (!expected_columns || !maximum_rows || columns != expected_columns ||
            rows != std::min<size_t>(tokens,maximum_rows) || rows > tokens || uint64_t(header[5]) != uint64_t(tokens) - rows)
            return fail("snapshot feature tail mismatch");
    } else if (expected_columns || columns || header[5]) {
        return fail("snapshot lacks required MTP features");
    }
    const size_t count = (uint64_t(tokens) + chunk_tokens - 1) / chunk_tokens;
    auto *rolling = ggml_get_tensor(ctx, rolling_name);
    auto *chunks = ggml_get_tensor(ctx, chunks_name);
    auto *features = ggml_get_tensor(ctx, features_name);
    if (!host_tensor(rolling, GGML_TYPE_I8, header[3], 1) ||
        !host_tensor(chunks, GGML_TYPE_I8, header[4], int64_t(count)) ||
        (rows ? !host_tensor(features, GGML_TYPE_F32, int64_t(columns), int64_t(rows)) : features != nullptr))
        return fail("snapshot payload tensor mismatch");
    size_t tensors = 0;
    for (auto *tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor))
        ++tensors;
    if (tensors != (rows ? 4u : 3u)) return fail("unexpected snapshot tensor roster");
    out = {tokens, rolling->data, size_t(header[3]),
        static_cast<const unsigned char *>(chunks->data), size_t(header[4]), count,
        features ? static_cast<const float *>(features->data) : nullptr,
        header[5], rows, columns};
    error.clear();
    return true;
}
void pack_deepseek4_prefix_snapshot(ggml_context *ctx,
        const DeepSeek4PagedCache &cache, const uint32_t *pages, size_t page_count,
        uint32_t tokens, const void *rolling_state, size_t rolling_bytes,
        const DeepSeek4PagedTargetFeatures &features) {
    const auto header = make_header(cache, tokens, features);
    if (!pages || page_count < (uint64_t(tokens) + DS4_PAGE_TOKENS - 1) / DS4_PAGE_TOKENS || !rolling_state ||
        rolling_bytes != size_t(header[3]))
        throw std::invalid_argument("snapshot source bounds");
    for (size_t i = 0; i < (uint64_t(tokens) + DS4_PAGE_TOKENS - 1) / DS4_PAGE_TOKENS; ++i)
        if (pages[i] >= cache.plan.physical_blocks)
            throw std::invalid_argument("snapshot source page bounds");
    auto *meta = ctx ? ggml_get_tensor(ctx, meta_name) : nullptr;
    if (!host_tensor(meta, GGML_TYPE_I64, 9, 1))
        throw std::invalid_argument("snapshot metadata allocation");
    // Write only into a new unpublished snapshot. Validate all remaining
    // descriptors before copying source payloads or publishing the result.
    std::memcpy(meta->data, header.data(), sizeof(header));
    DeepSeek4PrefixSnapshotView view;
    std::string error;
    if (!inspect_deepseek4_prefix_snapshot(ctx, cache, tokens, features.columns,
                                          features.rows, view, error))
        throw std::invalid_argument(error);
    std::memcpy(const_cast<void *>(view.rolling_state), rolling_state, rolling_bytes);
    auto *target = const_cast<unsigned char *>(view.chunks);
    for (size_t chunk = 0; chunk < view.chunk_count; ++chunk) {
        const uint32_t remaining = tokens - uint32_t(chunk * chunk_tokens);
        deepseek4_paged_prefix_pack_chunk(cache, pages + chunk * chunk_pages, page_count - chunk * chunk_pages,
            std::min(chunk_tokens, remaining), target + chunk * view.chunk_bytes, view.chunk_bytes);
    }
    if (features.rows)
        std::memcpy(const_cast<float *>(view.features), features.data,
                    features.rows * features.columns * sizeof(float));
}
DeepSeek4PrefixSnapshotView restore_deepseek4_prefix_snapshot_to_slot(
        ggml_context *ctx,DeepSeek4PagedCache &cache,SeqSlotManager &slots,
        int slot,uint32_t tokens,size_t columns,size_t maximum_rows,
        std::vector<uint32_t> &block_table) {
    DeepSeek4PrefixSnapshotView view;std::string error;
    if(!inspect_deepseek4_prefix_snapshot(ctx,cache,tokens,columns,maximum_rows,view,error))
        throw std::invalid_argument(error);
    if(!cache.pool||slot<0||uint32_t(slot)>=cache.plan.slots||
       size_t(slot)>=cache.engram_tokens.size())
        throw std::invalid_argument("snapshot target slot geometry");
    const auto seeded=slots.seed_restored_prefix(slot,int(tokens));
    if(!seeded.ok)throw std::logic_error("snapshot restore lost its prompt reservation");
    PagedKvSequenceSnapshot sequence;
    if(cache.pool->sequence(slots.slot(slot).handle,sequence)!=PagedKvStatus::Ok)
        throw std::logic_error("snapshot restore has no admitted page table");
    block_table=std::move(sequence.block_table);
    for(size_t chunk=0;chunk<view.chunk_count;++chunk)
        deepseek4_paged_prefix_unpack_chunk(cache,block_table.data()+chunk*chunk_pages,
            block_table.size()-chunk*chunk_pages,
            std::min(chunk_tokens,tokens-uint32_t(chunk*chunk_tokens)),
            view.chunks+chunk*view.chunk_bytes,view.chunk_bytes);
    deepseek4_paged_prefix_restore(cache,uint32_t(slot),view.rolling_state,view.rolling_bytes);
    return view;
}
PagedKvStatus materialize_deepseek4_prefix_snapshot(ggml_context *ctx,
        DeepSeek4PagedCache &cache, uint32_t tokens,
        size_t expected_columns, size_t maximum_rows,
        PagedKvPrefix &prefix, std::string &error) {
    DeepSeek4PrefixSnapshotView view;
    if (!inspect_deepseek4_prefix_snapshot(ctx, cache, tokens, expected_columns,
                                          maximum_rows, view, error))
        return PagedKvStatus::InvalidArgument;
    if (!cache.pool || cache.pool->block_size() != DS4_PAGE_TOKENS ||
        cache.pool->physical_block_count() != cache.plan.physical_blocks) {
        error = "snapshot target page-pool geometry mismatch";
        return PagedKvStatus::InvalidArgument;
    }
    const auto status = cache.pool->allocate_prefix(tokens, prefix);
    if (status != PagedKvStatus::Ok) {
        error = paged_kv_status_string(status);
        return status;
    }
    try {
        for (size_t chunk = 0; chunk < view.chunk_count; ++chunk)
            deepseek4_paged_prefix_unpack_chunk(cache, prefix.pages().data() + chunk * chunk_pages,
                prefix.pages().size() - chunk * chunk_pages,
                std::min(chunk_tokens, tokens - uint32_t(chunk * chunk_tokens)),
                view.chunks + chunk * view.chunk_bytes, view.chunk_bytes);
    } catch (...) {
        prefix.reset();
        throw;
    }
    error.clear();
    return PagedKvStatus::Ok;
}
} // namespace luce::common
