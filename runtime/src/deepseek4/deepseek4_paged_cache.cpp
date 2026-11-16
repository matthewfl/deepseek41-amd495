#include "deepseek4_paged_cache.h"

#include "deepseek4_page_layout.h"

#ifndef LUCE_DS4_PLAN_ONLY
#include "deepseek4_internal.h"
#include "ggml-alloc.h"
#if defined(LUCE_BACKEND_HIP)
#include "ggml-cuda.h"
#include <hip/hip_runtime.h>
#include "adaptive_mixed_registry.h"
#endif
#include "common/pinned_graph_metadata.h"
#include "common/pinned_ggml_context.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <limits>
#include <memory>

namespace luce::common {
namespace {
bool add_mul(uint64_t & dst, uint64_t a, uint64_t b) {
    if (a && b > std::numeric_limits<uint64_t>::max() / a) return false;
    const uint64_t v = a * b;
    if (dst > std::numeric_limits<uint64_t>::max() - v) return false;
    dst += v;
    return true;
}
}

DeepSeek4LayerGeometry deepseek4_layer_geometry_from_ratio(
        uint32_t ratio, int64_t head_dim, int64_t raw_rows, int64_t indexer_head_dim,
        bool is_kv_source, bool is_index_source) {
    DeepSeek4LayerGeometry g;
    g.ratio = ratio;
    g.head_dim = head_dim;
    g.raw_rows = raw_rows;
    g.is_kv_source = ratio > 0 && is_kv_source;
    g.is_index_source = ratio > 0 && is_index_source;
    g.has_comp = g.is_kv_source;
    if (g.has_comp) {
        // V4's ratio-4 CSA keeps the previous and current windows at double
        // width; every other pooling compressor keeps one window of `ratio`
        // rows; the ratio-1 latent is emitted per token and needs no state.
        if (ratio == 4) {
            g.comp_width = 2 * head_dim;
            g.comp_state_rows = 2 * (int64_t) ratio;
        } else if (ratio >= 2) {
            g.comp_width = head_dim;
            g.comp_state_rows = (int64_t) ratio;
        }
    }
    g.has_index = g.has_comp && g.is_index_source;
    if (g.has_index) {
        g.index_dim = indexer_head_dim;
        if (ratio == 4) {
            // V4 indexer compressor: width 2 * indexer head dim, same double buffer.
            g.index_state_width = 2 * indexer_head_dim;
            g.index_state_rows = 2 * (int64_t) ratio;
        }
    }
    return g;
}

bool plan_deepseek4_paged_pool_blocks(uint32_t max_ctx, uint32_t slots,
                                      uint64_t requested_tokens,
                                      uint32_t & physical_blocks) {
    physical_blocks = 0;
    if (!max_ctx || !slots) return false;
    const uint64_t blocks = requested_tokens
        ? 1 + (requested_tokens - 1) / DS4_PAGE_TOKENS
        : (1 + (uint64_t(max_ctx) - 1) / DS4_PAGE_TOKENS) * slots;
    if (!blocks) return false;
    if (blocks > UINT32_MAX / DS4_PAGE_TOKENS) return false;
    physical_blocks = static_cast<uint32_t>(blocks);
    return true;
}

bool prepare_deepseek4_gathered_lane_rows(
        const int32_t * slots, const int64_t * positions, uint32_t lanes,
        const int32_t * block_tables, uint32_t block_table_stride,
        uint32_t physical_blocks, uint32_t ratio,
        std::vector<DeepSeek4GatheredLaneRows> & out) {
    if (!slots || !positions || !block_tables || !block_table_stride ||
        !physical_blocks || (ratio != 0 && !ds4_compress_ratio_pages(ratio))) {
        return false;
    }
    std::vector<DeepSeek4GatheredLaneRows> prepared(lanes);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        auto & rows = prepared[lane];
        rows.slot = slots[lane];
        if (rows.slot < 0) continue; // Padding must remain entirely passive.
        // Padding lanes do not have a validated position. Keep the default
        // zero so inverse RoPE and compressor bookkeeping cannot inherit an
        // arbitrary positions[] value once callers use constant-width steps.
        rows.position = positions[lane];
        if (rows.position < 0) return false;
        const uint64_t pos = static_cast<uint64_t>(rows.position);
        // The current row is appended in-graph, so retain at most the 127
        // preceding rows that can coexist with it in the 128-row SWA window.
        const uint64_t first_raw = pos >= DS4_PAGE_TOKENS
            ? pos - DS4_PAGE_TOKENS + 1 : 0;
        rows.raw_history.reserve(static_cast<size_t>(pos - first_raw));
        for (uint64_t p = first_raw; p < pos; ++p) {
            rows.raw_history.push_back(
                int64_t(rows.slot) * DS4_PAGE_TOKENS + ds4_raw_ring_row(p));
        }
        rows.raw_history_valid =
            static_cast<uint32_t>(rows.raw_history.size());
        rows.raw_scatter = int64_t(rows.slot) * DS4_PAGE_TOKENS +
                           ds4_raw_ring_row(pos);
        // Validate all active pages even when this layer has no compressor.
        // Bound the position before reserving compressed history.
        const uint64_t current_logical_block = pos / DS4_PAGE_TOKENS;
        if (current_logical_block >= block_table_stride) return false;
        const int32_t * lane_table = block_tables + size_t(lane) * block_table_stride;
        for (uint64_t block = 0; block <= current_logical_block; ++block) {
            if (lane_table[block] < 0 || uint32_t(lane_table[block]) >= physical_blocks) {
                return false;
            }
        }
        if (!ratio) continue;
        const int32_t current_physical = lane_table[current_logical_block];

        // Every completed group before the current token contributes one
        // chronological row.  Looking up each logical page (rather than
        // assuming contiguous physical pages) is the reference behaviour.
        const uint64_t completed = pos / ratio;
        rows.compressed_history.resize(static_cast<size_t>(completed));
        // Supported compression groups tile each page exactly. All active
        // physical IDs were validated above, including the partial last page.
        // Walk those pages afresh on every invocation (including COW/rollback),
        // but fill their contiguous row ranges without dividing each row.
        const uint64_t rows_per_block = DS4_PAGE_TOKENS / ratio;
        for (uint64_t group = 0, block = 0; group < completed; ++block) {
            const uint64_t count = std::min(rows_per_block, completed - group);
            const uint64_t base = uint64_t(uint32_t(lane_table[block])) * rows_per_block;
            if (base > uint64_t(INT64_MAX) - (count - 1)) return false;
            for (uint64_t i = 0; i < count; ++i)
                rows.compressed_history[size_t(group + i)] = int64_t(base + i);
            group += count;
        }
        rows.compressed_history_valid =
            static_cast<uint32_t>(rows.compressed_history.size());
        uint64_t scatter = 0;
        if (!ds4_compressed_page_row(pos, uint32_t(current_physical), ratio, scatter,
                                     rows.compressed_emitted) ||
            scatter > uint64_t(INT64_MAX)) return false;
        if (rows.compressed_emitted) rows.compressed_scatter = int64_t(scatter);
        // Every 16-row logical key tile starts inside one validated physical
        // page. The complete tile, including invisible future columns, fits
        // because page_rows is a multiple of 16 and the allocation contains
        // every full physical page. The visible current row extends this same
        // prefix; no kernel needs a second packed cache to consume it.
        const uint32_t page_rows = DS4_PAGE_TOKENS / ratio;
        if (page_rows >= 32 && page_rows <= 128 && page_rows % 16 == 0)
            rows.indexer_page_rows = page_rows;
    }
    out = std::move(prepared);
    return true;
}

bool bucket_deepseek4_compressed_map(DeepSeek4GatheredLaneRows & row,
                                     uint32_t stride, uint32_t capacity) {
    if (!stride || row.slot < 0 || row.compressed_map_includes_current ||
        row.compressed_history.size() != row.compressed_history_valid ||
        (row.compressed_emitted && row.compressed_scatter < 0)) return false;
    const uint64_t visible = uint64_t(row.compressed_history_valid) +
        uint64_t(row.compressed_emitted);
    if (!visible || visible > capacity) return false;
    const uint64_t padded = std::min<uint64_t>(capacity,
        ((visible + stride - 1) / stride) * stride);
    if (row.compressed_emitted) row.compressed_history.push_back(row.compressed_scatter);
    row.compressed_history.resize(size_t(padded), 0);
    row.compressed_history_valid = uint32_t(visible);
    row.compressed_map_includes_current = true;
    return true;
}

bool plan_deepseek4_paged_cache(uint32_t head_dim, uint32_t indexer_head_dim,
                                uint32_t slots, uint32_t max_ctx,
                                uint32_t physical_blocks,
                                const std::vector<DeepSeek4LayerGeometry> & layers,
                                DeepSeek4PagedCachePlan & out) {
    DeepSeek4PagedCachePlan p;
    if (!head_dim || !indexer_head_dim || !slots || !max_ctx ||
        !physical_blocks || layers.empty() ||
        physical_blocks > UINT32_MAX / DS4_PAGE_TOKENS) return false;
    p.slots = slots; p.max_ctx = max_ctx; p.physical_blocks = physical_blocks;
    p.max_blocks_per_sequence = 1 + (max_ctx - 1) / DS4_PAGE_TOKENS;
    p.ratios.resize(layers.size());
    p.physical_rows.resize(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const DeepSeek4LayerGeometry & g = layers[i];
        const uint32_t r = g.ratio;
        p.ratios[i] = r;
        if (r != 0 && !ds4_compress_ratio_pages(r)) return false;
        if (uint64_t(g.head_dim) != head_dim || uint64_t(g.raw_rows) != DS4_PAGE_TOKENS) return false;
        if (!add_mul(p.raw_bytes, uint64_t(head_dim) * DS4_PAGE_TOKENS * 2, slots)) return false;
        if (!g.has_comp) continue;
        uint64_t rows = 0;
        if (!ds4_compressed_page_capacity(physical_blocks, r, rows)) return false;
        p.physical_rows[i] = rows;
        if (!add_mul(p.compressed_bytes, uint64_t(head_dim) * 2, rows)) return false;
        if (g.has_comp_state() &&
            !add_mul(p.state_bytes, uint64_t(g.comp_width) * uint64_t(g.comp_state_rows) * 8, slots)) {
            return false; // KV + score F32
        }
        if (g.has_index) {
            if (uint64_t(g.index_dim) != indexer_head_dim) return false;
            if (!add_mul(p.compressed_bytes, uint64_t(indexer_head_dim) * 2, rows)) return false;
            if (g.has_index_state() &&
                !add_mul(p.state_bytes,
                         uint64_t(g.index_state_width) * uint64_t(g.index_state_rows) * 8, slots)) {
                return false;
            }
        }
    }
    p.total_persistent_bytes = p.raw_bytes;
    if (p.total_persistent_bytes > UINT64_MAX - p.compressed_bytes) return false;
    p.total_persistent_bytes += p.compressed_bytes;
    if (p.total_persistent_bytes > UINT64_MAX - p.state_bytes) return false;
    p.total_persistent_bytes += p.state_bytes;
    out = std::move(p);
    return true;
}

bool plan_deepseek4_paged_cache(uint32_t head_dim, uint32_t indexer_head_dim,
                                uint32_t slots, uint32_t max_ctx,
                                uint32_t physical_blocks,
                                const std::vector<uint32_t> & ratios,
                                DeepSeek4PagedCachePlan & out) {
    std::vector<DeepSeek4LayerGeometry> layers;
    layers.reserve(ratios.size());
    for (uint32_t r : ratios) {
        layers.push_back(deepseek4_layer_geometry_from_ratio(
            r, head_dim, DS4_PAGE_TOKENS, indexer_head_dim,
            /*is_kv_source=*/r > 0, /*is_index_source=*/r == 4));
    }
    return plan_deepseek4_paged_cache(head_dim, indexer_head_dim, slots, max_ctx,
                                      physical_blocks, layers, out);
}

#ifndef LUCE_DS4_PLAN_ONLY
static bool define_deepseek4_paged_tensors(const DeepSeek4Weights &w,
                                           const std::vector<DeepSeek4LayerGeometry> &geometry,
                                           const DeepSeek4PagedCachePlan &plan,
                                           DeepSeek4PagedCache &out) {
    out.plan = plan;
    out.layers.resize(w.n_layer);
    out.engram_tokens.resize(plan.slots);
    const auto slots = plan.slots;
    // Readers of a shared compressed cache (V4.1) keep their ratio but own no
    // rows; bind through ds4_comp_cache() to reach the source's tensors.
    for (int il = 0; il < w.n_layer; ++il) {
        auto &l = out.layers[il];
        const DeepSeek4LayerGeometry &g = geometry[il];
        l.ratio = g.ratio;
        l.physical_rows = plan.physical_rows[il];
        l.raw_kv = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F16, w.head_dim, DS4_PAGE_TOKENS, slots);
        if (!g.has_comp)
            continue;
        l.comp_kv = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, w.head_dim, l.physical_rows);
        if (g.has_comp_state()) {
            l.attn_compressor.state_kv =
                ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows, slots);
            l.attn_compressor.state_score =
                ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, g.comp_width, g.comp_state_rows, slots);
        }
        if (g.has_index) {
            l.index_comp_kv =
                ggml_new_tensor_2d(out.ctx, GGML_TYPE_F16, g.index_dim, l.physical_rows);
            if (g.has_index_state()) {
                l.indexer_compressor.state_kv = ggml_new_tensor_3d(
                    out.ctx, GGML_TYPE_F32, g.index_state_width, g.index_state_rows, slots);
                l.indexer_compressor.state_score = ggml_new_tensor_3d(
                    out.ctx, GGML_TYPE_F32, g.index_state_width, g.index_state_rows, slots);
            }
        }
    }
    uint64_t raw_bytes = 0, compressed_bytes = 0, state_bytes = 0;
    for (const auto &layer : out.layers) {
        raw_bytes += ggml_nbytes(layer.raw_kv);
        for (const auto *tensor : {layer.comp_kv, layer.index_comp_kv}) {
            if (tensor)
                compressed_bytes += ggml_nbytes(tensor);
        }
        for (const auto *tensor :
             {layer.attn_compressor.state_kv, layer.attn_compressor.state_score,
              layer.indexer_compressor.state_kv, layer.indexer_compressor.state_score}) {
            if (tensor)
                state_bytes += ggml_nbytes(tensor);
        }
    }
    if (raw_bytes != plan.raw_bytes || compressed_bytes != plan.compressed_bytes ||
        state_bytes != plan.state_bytes) {
        std::fprintf(stderr,
                     "[deepseek4] paged cache tensor sizes disagree with allocation plan\n");
        free_deepseek4_paged_cache(out);
        return false;
    }
    return true;
}

bool describe_deepseek4_paged_cache(const DeepSeek4Weights &w, uint32_t slots, uint32_t max_ctx,
                                    uint32_t physical_blocks, DeepSeek4PagedCache &out) {
    free_deepseek4_paged_cache(out);
    const auto geometry = deepseek4_layer_geometries(w);
    DeepSeek4PagedCachePlan plan;
    if (w.n_layer <= 0 || geometry.size() != size_t(w.n_layer) ||
        !plan_deepseek4_paged_cache(w.head_dim, w.n_indexer_head_dim, slots, max_ctx,
                                    physical_blocks, geometry, plan))
        return false;
    out.ctx = ggml_init({ggml_tensor_overhead() * size_t(w.n_layer * 9 + 5) + 4096, nullptr, true});
    if (!out.ctx)
        return false;
    return define_deepseek4_paged_tensors(w, geometry, plan, out);
}

uint64_t size_deepseek4_paged_cache_allocation(const DeepSeek4Weights &w,
        ggml_backend_buffer_type_t buft, uint32_t slots, uint32_t max_ctx, uint32_t blocks) {
    DeepSeek4PagedCache description;
    struct Cleanup {DeepSeek4PagedCache &c;~Cleanup(){free_deepseek4_paged_cache(c);}} cleanup{description};
    if(!buft || !describe_deepseek4_paged_cache(w,slots,max_ctx,blocks,description))
        throw std::invalid_argument("canonical KV allocation proof failed");
    const uint64_t native=ggml_backend_alloc_ctx_tensors_from_buft_size(description.ctx,buft);
    const uint64_t metadata=ggml_tensor_overhead()*size_t(w.n_layer*9+5)+4096;
    if(native>UINT64_MAX-8190-metadata)throw std::overflow_error("canonical KV allocation proof overflow");
    // Physical buffer and pinned graph-context owner are separately charged.
    return (native+4095)/4096*4096+(metadata+4095)/4096*4096;
}

bool create_deepseek4_paged_cache(ggml_backend_t backend,
                                  const DeepSeek4Weights & w, uint32_t slots,
                                  uint32_t max_ctx, uint32_t physical_blocks,
                                  DeepSeek4PagedCache & out) {
    free_deepseek4_paged_cache(out);
    DeepSeek4PagedCachePlan plan;
    const std::vector<DeepSeek4LayerGeometry> geometry = deepseek4_layer_geometries(w);
    if (!backend || w.n_layer <= 0 || geometry.size() != size_t(w.n_layer) ||
        !plan_deepseek4_paged_cache(w.head_dim, w.n_indexer_head_dim, slots,
                                    max_ctx, physical_blocks, geometry, plan)) return false;
    auto *page_metadata_resource=std::pmr::get_default_resource();
#if defined(LUCE_BACKEND_HIP)
    if(w.adaptive_runtime)page_metadata_resource=w.adaptive_runtime->owner_metadata_pool()->resource();
#endif
    try { out.pool = std::make_unique<PagedKvPool>(physical_blocks, slots, DS4_PAGE_TOKENS,page_metadata_resource); }
    catch (...) { free_deepseek4_paged_cache(out); return false; }
    ggml_init_params ip{ggml_tensor_overhead() * size_t(w.n_layer * 9 + 5) + 4096, nullptr, true};
    try {
#if defined(LUCE_BACKEND_HIP)
    if(w.adaptive_runtime) {
        // This startup arena is a real native host payload, independent of
        // the small pointer/counter roster and native-device KV allocation.
        auto pool=w.adaptive_runtime->owner_metadata_pool();
        auto ticket=ggml_backend_cuda_reserve_workspace(backend,ip.mem_size,ggml_cuda_workspace_kind::HostGraphBuffer);
        auto owner=PinnedGraphMetadata::create(pool,ip.mem_size,std::move(ticket));
        out.ctx=pinned_ggml_init({owner->size(),owner->data(),true},pool,owner);
    } else
#endif
    out.ctx = ggml_init(ip);
    } catch(...) { free_deepseek4_paged_cache(out);return false; }
    if (!out.ctx) { free_deepseek4_paged_cache(out); return false; }
    if (!define_deepseek4_paged_tensors(w,geometry,plan,out)) return false;
    out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
    if (!out.buf) { free_deepseek4_paged_cache(out); return false; }
    ggml_backend_buffer_clear(out.buf, 0);
    return true;
}

bool resize_deepseek4_paged_cache(ggml_backend_t backend, const DeepSeek4Weights &w,
                                 uint32_t blocks, DeepSeek4PagedCache &cache) {
    if (!backend || !cache.buf || !cache.pool || !blocks ||
        uint64_t(blocks) * DS4_PAGE_TOKENS > UINT32_MAX ||
        blocks < cache.pool->minimum_physical_blocks()) return false;
    if (blocks == cache.plan.physical_blocks) return true;
    ggml_backend_synchronize(backend);
    deepseek4_release_paged_gathered_runtime(cache);
    DeepSeek4PagedCache replacement;
    struct Cleanup {
        DeepSeek4PagedCache &cache;
        ~Cleanup() { free_deepseek4_paged_cache(cache); }
    } cleanup{replacement};
    if (!create_deepseek4_paged_cache(backend, w, cache.plan.slots,
                                     cache.plan.max_ctx, blocks, replacement)) return false;
    auto copy = [&](ggml_tensor *src, ggml_tensor *dst) {
        if (!src || !dst) return src == dst;
        const size_t bytes = std::min(ggml_nbytes(src), ggml_nbytes(dst));
#if defined(LUCE_BACKEND_HIP)
        // Direct device copy only: no hidden pageable staging allocation.
        auto stream = static_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        return hipMemcpyAsync(dst->data, src->data, bytes,
                              hipMemcpyDeviceToDevice, stream) == hipSuccess;
#else
        if (!ggml_backend_buffer_is_host(src->buffer) ||
            !ggml_backend_buffer_is_host(dst->buffer)) return false;
        std::memcpy(dst->data, src->data, bytes);
        return true;
#endif
    };
    for (size_t il = 0; il < cache.layers.size(); ++il) {
        const auto &src = cache.layers[il];
        auto &dst = replacement.layers[il];
        if (!copy(src.raw_kv, dst.raw_kv) || !copy(src.comp_kv, dst.comp_kv) ||
            !copy(src.index_comp_kv, dst.index_comp_kv) ||
            !copy(src.attn_compressor.state_kv, dst.attn_compressor.state_kv) ||
            !copy(src.attn_compressor.state_score, dst.attn_compressor.state_score) ||
            !copy(src.indexer_compressor.state_kv, dst.indexer_compressor.state_kv) ||
            !copy(src.indexer_compressor.state_score, dst.indexer_compressor.state_score)) {
            ggml_backend_synchronize(backend);
            return false;
        }
    }
    ggml_backend_synchronize(backend);
    // Do not replace the pool: prefix leases and slot managers reference its
    // identity. All payload migration is complete before capacity publication.
    if (cache.pool->resize_physical_blocks(blocks) != PagedKvStatus::Ok) return false;
    std::swap(cache.ctx, replacement.ctx);
    std::swap(cache.buf, replacement.buf);
    std::swap(cache.plan, replacement.plan);
    cache.layers.swap(replacement.layers);
    return true;
}

void reset_deepseek4_paged_slot(DeepSeek4PagedCache & c, uint32_t slot) {
    if (!c.buf || slot >= c.plan.slots) return;
    auto clear_slot = [slot](ggml_tensor * tensor) {
        if (!tensor || tensor->ne[2] <= (int64_t) slot) return;
        const size_t bytes = tensor->nb[2];
        // Backend memset avoids a pageable host payload on slot retirement.
        ggml_backend_tensor_memset(tensor,0,size_t(slot)*bytes,bytes);
    };
    // A new sequence starts with no n-gram context.
    if (slot < c.engram_tokens.size()) c.engram_tokens[slot].reset();
    for (DeepSeek4PagedLayerCache & layer : c.layers) {
        clear_slot(layer.attn_compressor.state_kv);
        clear_slot(layer.attn_compressor.state_score);
        clear_slot(layer.indexer_compressor.state_kv);
        clear_slot(layer.indexer_compressor.state_score);
    }
}

void free_deepseek4_paged_cache(DeepSeek4PagedCache & c) {
    deepseek4_release_paged_gathered_runtime(c);
    if (c.buf) { ggml_backend_buffer_free(c.buf); c.buf = nullptr; }
    if (c.ctx) { ggml_free(c.ctx); c.ctx = nullptr; }
    c.pool.reset(); c.layers.clear(); c.plan = {};
}
#endif
} // namespace luce::common
