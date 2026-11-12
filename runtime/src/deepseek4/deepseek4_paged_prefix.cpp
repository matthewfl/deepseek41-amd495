#include "deepseek4_paged_prefix.h"
#include "deepseek4_internal.h"
#include "deepseek4_page_layout.h"
#if defined(LUCE_BACKEND_HIP)
#include "ggml-cuda.h"
#include <hip/hip_runtime.h>
#endif
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace luce::common {
namespace {
template <class Visit> void state_planes(const DeepSeek4PagedCache &cache, Visit visit) {
    for (const auto &layer : cache.layers)
        for (auto *plane :
             {layer.raw_kv, layer.attn_compressor.state_kv, layer.attn_compressor.state_score,
              layer.indexer_compressor.state_kv, layer.indexer_compressor.state_score})
            if (plane)
                visit(plane);
}
size_t add(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a)
        throw std::overflow_error("paged prefix state size");
    return a + b;
}
int copy_cache_bytes(const ggml_tensor *from, size_t source_offset, ggml_tensor *to,
                     size_t target_offset, size_t bytes, bool &device_fenced) {
#if defined(LUCE_BACKEND_HIP)
    if (!from->buffer || !to->buffer || source_offset > ggml_nbytes(from) ||
        bytes > ggml_nbytes(from) - source_offset || target_offset > ggml_nbytes(to) ||
        bytes > ggml_nbytes(to) - target_offset)
        return -1;
    auto type = ggml_backend_buffer_get_type(from->buffer);
    if (type != ggml_backend_buffer_get_type(to->buffer))
        return 0;
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess)
        return -1;
    for (int device = 0; device < devices; ++device)
        if (type == ggml_backend_cuda_buffer_type(device)) {
            int previous = 0;
            if (hipGetDevice(&previous) != hipSuccess || hipSetDevice(device) != hipSuccess)
                return -1;
            hipError_t status = hipSuccess;
            // Producer graphs may use a non-default stream. Fence once before
            // importing, and keep synchronous copies complete before retirement.
            if (!device_fenced) {
                status = hipDeviceSynchronize();
                device_fenced = status == hipSuccess;
            }
            if (status == hipSuccess)
                status = hipMemcpy(static_cast<char *>(to->data) + target_offset,
                                   static_cast<const char *>(from->data) + source_offset, bytes,
                                   hipMemcpyDeviceToDevice);
            if (hipSetDevice(previous) != hipSuccess)
                return -1;
            return status == hipSuccess ? 1 : -1;
        }
#else
    (void)from;
    (void)source_offset;
    (void)to;
    (void)target_offset;
    (void)bytes;
    (void)device_fenced;
#endif
    return 0;
}
} // namespace
size_t deepseek4_paged_prefix_state_bytes(const DeepSeek4PagedCache &cache) {
    size_t bytes = sizeof(DeepSeek4EngramTokens);
    state_planes(cache, [&](const ggml_tensor *plane) { bytes = add(bytes, plane->nb[2]); });
    return bytes;
}
size_t deepseek4_paged_prefix_page_bytes(const DeepSeek4PagedCache &cache) {
    size_t bytes = 0;
    for (const auto &layer : cache.layers)
        if (layer.ratio)
            for (auto *plane : {layer.comp_kv, layer.index_comp_kv})
                if (plane)
                    bytes = std::max(bytes, size_t(DS4_PAGE_TOKENS / layer.ratio) * plane->nb[1]);
    return bytes;
}
void deepseek4_paged_prefix_save(const DeepSeek4PagedCache &cache, uint32_t slot, void *state,
                                 size_t bytes) {
    if (slot >= cache.plan.slots || slot >= cache.engram_tokens.size() || !state ||
        bytes < deepseek4_paged_prefix_state_bytes(cache))
        throw std::invalid_argument("paged prefix capture state bounds");
    auto *data = static_cast<unsigned char *>(state);
    std::memcpy(data, &cache.engram_tokens[slot], sizeof(DeepSeek4EngramTokens));
    data += sizeof(DeepSeek4EngramTokens);
    state_planes(cache, [&](const ggml_tensor *plane) {
        ggml_backend_tensor_get(plane, data, size_t(slot) * plane->nb[2], plane->nb[2]);
        data += plane->nb[2];
    });
}
void deepseek4_paged_prefix_restore(DeepSeek4PagedCache &cache, uint32_t slot, const void *state,
                                    size_t bytes) {
    if (slot >= cache.plan.slots || slot >= cache.engram_tokens.size() || !state ||
        bytes < deepseek4_paged_prefix_state_bytes(cache))
        throw std::invalid_argument("paged prefix restore state bounds");
    auto *data = static_cast<const unsigned char *>(state);
    std::memcpy(&cache.engram_tokens[slot], data, sizeof(DeepSeek4EngramTokens));
    data += sizeof(DeepSeek4EngramTokens);
    state_planes(cache, [&](ggml_tensor *plane) {
        ggml_backend_tensor_set(plane, data, size_t(slot) * plane->nb[2], plane->nb[2]);
        data += plane->nb[2];
    });
}
namespace {
constexpr uint32_t prefix_chunk_tokens = 512;
template <class Visit>
void chunk_planes(const DeepSeek4PagedCache &cache, Visit visit) {
    for (const auto &layer : cache.layers) {
        if (!layer.comp_kv && !layer.index_comp_kv) continue;
        if (!layer.ratio || DS4_PAGE_TOKENS % layer.ratio)
            throw std::invalid_argument("unsupported prefix chunk compression ratio");
        for (auto *plane : {layer.comp_kv,layer.index_comp_kv}) if (plane) {
            const uint64_t rows=uint64_t(cache.plan.physical_blocks)*(DS4_PAGE_TOKENS/layer.ratio);
            if (!plane->buffer || !ggml_is_contiguous(plane) || plane->ne[1]<0 ||
                uint64_t(plane->ne[1])<rows || plane->ne[2]!=1 || plane->ne[3]!=1 ||
                plane->nb[1]>SIZE_MAX/(prefix_chunk_tokens/layer.ratio))
                throw std::invalid_argument("invalid prefix chunk plane geometry");
            visit(plane,layer.ratio);
        }
    }
}
void validate_chunk(const DeepSeek4PagedCache &cache,const uint32_t *pages,
        size_t page_count,uint32_t tokens,const void *data,size_t bytes,bool restoring) {
    if (!data || !pages || !tokens || tokens>prefix_chunk_tokens ||
        page_count<(tokens+DS4_PAGE_TOKENS-1)/DS4_PAGE_TOKENS ||
        bytes<deepseek4_paged_prefix_chunk_bytes(cache))
        throw std::invalid_argument("prefix chunk transport bounds");
    const size_t count=(tokens+DS4_PAGE_TOKENS-1)/DS4_PAGE_TOKENS;
    for(size_t i=0;i<count;++i) {
        if(pages[i]>=cache.plan.physical_blocks)
            throw std::invalid_argument("prefix chunk physical page bounds");
        if(restoring)for(size_t j=0;j<i;++j)if(pages[i]==pages[j])
            throw std::invalid_argument("prefix chunk restore aliases a writable page");
    }
}
}
size_t deepseek4_paged_prefix_chunk_bytes(const DeepSeek4PagedCache &cache) {
    size_t bytes=0;
    chunk_planes(cache,[&](const ggml_tensor *plane,uint32_t ratio) {
        bytes=add(bytes,size_t(prefix_chunk_tokens/ratio)*plane->nb[1]);
    });
    if(!bytes)throw std::invalid_argument("prefix chunk has no compressed planes");
    return bytes;
}
void deepseek4_paged_prefix_pack_chunk(const DeepSeek4PagedCache &cache,
        const uint32_t *pages,size_t page_count,uint32_t tokens,void *data,size_t bytes) {
    validate_chunk(cache,pages,page_count,tokens,data,bytes,false);
    auto *target=static_cast<unsigned char*>(data);
    std::memset(target,0,deepseek4_paged_prefix_chunk_bytes(cache));
    chunk_planes(cache,[&](const ggml_tensor *plane,uint32_t ratio) {
        const size_t rows_per_page=DS4_PAGE_TOKENS/ratio;
        const size_t visible=tokens/ratio;
        for(size_t row=0;row<visible;row+=rows_per_page) {
            const size_t count=std::min(rows_per_page,visible-row);
            ggml_backend_tensor_get(plane,target+row*plane->nb[1],
                size_t(pages[row/rows_per_page])*rows_per_page*plane->nb[1],count*plane->nb[1]);
        }
        target+=size_t(prefix_chunk_tokens/ratio)*plane->nb[1];
    });
}
void deepseek4_paged_prefix_unpack_chunk(DeepSeek4PagedCache &cache,
        const uint32_t *pages,size_t page_count,uint32_t tokens,const void *data,size_t bytes) {
    validate_chunk(cache,pages,page_count,tokens,data,bytes,true);
    const auto *source=static_cast<const unsigned char*>(data);
    const size_t count=(tokens+DS4_PAGE_TOKENS-1)/DS4_PAGE_TOKENS;
    chunk_planes(cache,[&](ggml_tensor *plane,uint32_t ratio) {
        const size_t page_bytes=size_t(DS4_PAGE_TOKENS/ratio)*plane->nb[1];
        for(size_t i=0;i<count;++i)
            ggml_backend_tensor_set(plane,source+i*page_bytes,size_t(pages[i])*page_bytes,page_bytes);
        source+=size_t(prefix_chunk_tokens/ratio)*plane->nb[1];
    });
}

void deepseek4_paged_prefix_copy_page(DeepSeek4PagedCache &cache, uint32_t source,
                                      uint32_t destination, void *scratch, size_t bytes) {
    if (source >= cache.plan.physical_blocks || destination >= cache.plan.physical_blocks ||
        !scratch || bytes < deepseek4_paged_prefix_page_bytes(cache))
        throw std::invalid_argument("paged prefix partial page bounds");
    for (auto &layer : cache.layers)
        if (layer.ratio)
            for (auto *plane : {layer.comp_kv, layer.index_comp_kv})
                if (plane) {
                    const size_t page_bytes = size_t(DS4_PAGE_TOKENS / layer.ratio) * plane->nb[1];
                    ggml_backend_tensor_get(plane, scratch, size_t(source) * page_bytes,
                                            page_bytes);
                    ggml_backend_tensor_set(plane, scratch, size_t(destination) * page_bytes,
                                            page_bytes);
                }
}
bool import_deepseek4_paged_slot_range(const DeepSeek4Cache &src, int first_token, int n_tokens,
                                       DeepSeek4PagedCache &dst, uint32_t slot,
                                       const int32_t *block_table, uint32_t block_table_len,
                                       std::string &error, bool require_device_copy) {
    const auto fail = [&](const char *why) {
        error = why;
        return false;
    };
    if (!dst.buf || slot >= dst.plan.slots || n_tokens <= 0 || first_token < 0 ||
        first_token > n_tokens || !block_table || dst.engram_tokens.size() < dst.plan.slots ||
        src.layers.size() != dst.layers.size())
        return fail("invalid paged import request");
    const uint64_t blocks_needed = (uint64_t(n_tokens) + DS4_PAGE_TOKENS - 1) / DS4_PAGE_TOKENS;
    if (blocks_needed > block_table_len)
        return fail("paged import exceeds the block table");
    for (uint64_t b = 0; b < blocks_needed; ++b) {
        if (block_table[b] < 0 || uint32_t(block_table[b]) >= dst.plan.physical_blocks)
            return fail("paged import block is not allocated");
    }
    const auto same_rows = [](const ggml_tensor *a, const ggml_tensor *b) {
        return a && b && a->type == b->type && a->ne[0] == b->ne[0] && a->nb[1] == b->nb[1];
    };
    // Native same-device import needs no host staging payload. Legacy callers
    // may retain their portable fallback; admitted adaptive staging forbids it.
    bool device_fenced = false;
    const auto device_copy = [&](const ggml_tensor *from, size_t source_offset, ggml_tensor *to,
                                  size_t target_offset, size_t bytes) {
        return copy_cache_bytes(from, source_offset, to, target_offset, bytes, device_fenced);
    };
    // One whole slot plane of a [width, rows, slots] tensor from a [width, rows] one.
    const auto copy_plane = [&](const ggml_tensor *from, ggml_tensor *to) {
        if (!from && !to)
            return true;
        if (!same_rows(from, to) || from->ne[1] != to->ne[1] || ggml_nbytes(from) != to->nb[2])
            return false;
        const int direct = device_copy(from, 0, to, size_t(slot) * to->nb[2], ggml_nbytes(from));
        if (direct != 0)
            return direct > 0;
        if (require_device_copy)
            return false;
        std::vector<uint8_t> host(ggml_nbytes(from));
        ggml_backend_tensor_get(from, host.data(), 0, host.size());
        ggml_backend_tensor_set(to, host.data(), size_t(slot) * to->nb[2], host.size());
        return true;
    };
    // Completed compression groups, chronological in src, paged in dst.
    // Groups inside one logical block land on consecutive rows of its page.
    const auto copy_groups = [&](const ggml_tensor *from, ggml_tensor *to, uint32_t ratio,
                                 int groups) {
        const int first_group = first_token / int(ratio);
        if (first_group == groups)
            return true;
        if (!same_rows(from, to) || groups > from->ne[1])
            return false;
        // Each physical page receives one contiguous chronological run.
        // Portable host transport is allocated lazily only if explicitly allowed.
        std::vector<uint8_t> host;
        const int per_block = int(DS4_PAGE_TOKENS / ratio);
        for (int g = first_group; g < groups;) {
            const uint64_t end_token = uint64_t(g) * ratio + ratio - 1;
            const uint64_t logical = end_token / DS4_PAGE_TOKENS;
            uint64_t row = 0;
            bool emitted = false;
            if (!ds4_compressed_page_row(end_token, uint32_t(block_table[logical]), ratio, row,
                                         emitted) ||
                !emitted || row >= uint64_t(to->ne[1]))
                return false;
            const int run =
                std::min(groups - g, per_block - int((end_token % DS4_PAGE_TOKENS) / ratio));
            const int direct = device_copy(from, size_t(g) * from->nb[1], to,
                                           size_t(row) * to->nb[1], size_t(run) * from->nb[1]);
            if (direct < 0)
                return false;
            if (!direct) {
                if (require_device_copy)
                    return false;
                if (host.empty()) {
                    host.resize(size_t(groups - first_group) * from->nb[1]);
                    ggml_backend_tensor_get(from, host.data(), size_t(first_group) * from->nb[1],
                                            host.size());
                }
                ggml_backend_tensor_set(to, host.data() + size_t(g - first_group) * from->nb[1],
                                        size_t(row) * to->nb[1], size_t(run) * from->nb[1]);
            }
            g += run;
        }
        return true;
    };
    for (size_t il = 0; il < dst.layers.size(); ++il) {
        const DeepSeek4LayerCache &s = src.layers[il];
        DeepSeek4PagedLayerCache &d = dst.layers[il];
        // The single-request ring has the paged ring's 128 rows and the same
        // position % 128 indexing, so the whole ring moves as one plane.
        if (!same_rows(s.raw_kv, d.raw_kv) || s.raw_kv->ne[1] != int64_t(DS4_PAGE_TOKENS) ||
            ggml_nbytes(s.raw_kv) != d.raw_kv->nb[2])
            return fail("raw ring layouts differ");
        if (!copy_plane(s.raw_kv, d.raw_kv))
            return fail("raw ring copy failed");
        // A layer reading another layer's compressed rows (V4.1) owns none.
        if (!d.ratio || !d.comp_kv)
            continue;
        const int groups = n_tokens / int(d.ratio);
        if (s.n_comp != groups)
            return fail("compressed row count does not match the prefix");
        if (!copy_groups(s.comp_kv, d.comp_kv, d.ratio, groups))
            return fail("compressed row copy failed");
        if (!copy_plane(s.attn_compressor.state_kv, d.attn_compressor.state_kv) ||
            !copy_plane(s.attn_compressor.state_score, d.attn_compressor.state_score))
            return fail("compressor state copy failed");
        if (d.index_comp_kv) {
            if (s.n_index_comp != groups)
                return fail("indexer row count does not match the prefix");
            if (!copy_groups(s.index_comp_kv, d.index_comp_kv, d.ratio, groups) ||
                !copy_plane(s.indexer_compressor.state_kv, d.indexer_compressor.state_kv) ||
                !copy_plane(s.indexer_compressor.state_score, d.indexer_compressor.state_score))
                return fail("indexer copy failed");
        }
    }
    dst.engram_tokens[slot] = src.engram_tokens;
    return true;
}

// Restore paged history to the chronological cache consumed by bulk prefill.
// Only KV/state move: no prefix neural-network work is recomputed.
bool export_deepseek4_paged_slot(const DeepSeek4PagedCache &src, uint32_t slot,
        const int32_t *table, uint32_t length, int tokens, DeepSeek4Cache &dst,
        std::string &error, bool require_device_copy) {
    const auto fail = [&](const char *why) { error = why; return false; };
    if (!src.buf || !dst.buf || tokens <= 0 || tokens > dst.max_ctx ||
            slot >= src.plan.slots || slot >= src.engram_tokens.size() || !table ||
            src.layers.size() != dst.layers.size()) return fail("invalid paged export request");
    const size_t blocks = (size_t(tokens) + DS4_PAGE_TOKENS - 1) / DS4_PAGE_TOKENS;
    if (blocks > length) return fail("paged export exceeds block table");
    for (size_t i = 0; i < blocks; ++i)
        if (table[i] < 0 || uint32_t(table[i]) >= src.plan.physical_blocks)
            return fail("paged export block is not allocated");
    bool fenced = false;
    const auto copy = [&](const ggml_tensor *from, size_t so, ggml_tensor *to, size_t off, size_t bytes) {
        if (so > ggml_nbytes(from) || bytes > ggml_nbytes(from)-so ||
                off > ggml_nbytes(to) || bytes > ggml_nbytes(to)-off) return false;
        const int direct = copy_cache_bytes(from, so, to, off, bytes, fenced);
        if (direct) return direct > 0;
        if (require_device_copy) return false;
        std::vector<unsigned char> data(bytes);
        ggml_backend_tensor_get(from,data.data(),so,bytes);
        ggml_backend_tensor_set(to,data.data(),off,bytes);
        return true;
    };
    const auto same = [](const ggml_tensor *a,const ggml_tensor *b) {
        return a && b && a->type==b->type && a->ne[0]==b->ne[0] && a->nb[1]==b->nb[1];
    };
    const auto plane = [&](const ggml_tensor *from,ggml_tensor *to) {
        if (!from && !to) return true;
        return same(from,to) && ggml_nbytes(to)==from->nb[2] &&
            copy(from,size_t(slot)*from->nb[2],to,0,ggml_nbytes(to));
    };
    const auto groups = [&](const ggml_tensor *from,ggml_tensor *to,uint32_t ratio) {
        if (!from && !to) return true;
        if (!same(from,to) || !ratio || DS4_PAGE_TOKENS%ratio) return false;
        const int count=tokens/int(ratio), per_page=DS4_PAGE_TOKENS/int(ratio);
        if (count>to->ne[1]) return false;
        for (int g=0;g<count;) {
            const int run=std::min(count-g,per_page-g%per_page);
            const size_t row=size_t(table[g/per_page])*per_page+g%per_page;
            if (!copy(from,row*from->nb[1],to,size_t(g)*to->nb[1],size_t(run)*to->nb[1])) return false;
            g+=run;
        }
        return true;
    };
    for (size_t i=0;i<src.layers.size();++i) {
        const auto &a=src.layers[i];auto &b=dst.layers[i];
        if (!plane(a.raw_kv,b.raw_kv)) return fail("paged export raw ring copy failed");
        if (!a.ratio || !a.comp_kv) continue;
        if (!groups(a.comp_kv,b.comp_kv,a.ratio) ||
                !groups(a.index_comp_kv,b.index_comp_kv,a.ratio) ||
                !plane(a.attn_compressor.state_kv,b.attn_compressor.state_kv) ||
                !plane(a.attn_compressor.state_score,b.attn_compressor.state_score) ||
                !plane(a.indexer_compressor.state_kv,b.indexer_compressor.state_kv) ||
                !plane(a.indexer_compressor.state_score,b.indexer_compressor.state_score))
            return fail("paged export compressed history/state copy failed");
        b.n_comp=tokens/int(a.ratio);
        b.n_index_comp=a.index_comp_kv?b.n_comp:0;
    }
    dst.cur_pos=tokens;dst.engram_tokens=src.engram_tokens[slot];
    return true;
}

bool import_deepseek4_paged_slot(const DeepSeek4Cache &src, int tokens, DeepSeek4PagedCache &dst,
                                 uint32_t slot, const int32_t *table, uint32_t length,
                                 std::string &error, bool device_copy) {
    return import_deepseek4_paged_slot_range(src, 0, tokens, dst, slot, table, length, error,
                                             device_copy);
}

} // namespace luce::common
