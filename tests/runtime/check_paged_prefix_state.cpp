#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstring>
#include <vector>
using namespace luce::common;
int main() {
    ggml_init_params params{ggml_tensor_overhead() * 32 + 4096, nullptr, true};
    auto *ctx = ggml_init(params);
    assert(ctx);
    DeepSeek4PagedCache cache;
    cache.plan.slots = 2;
    cache.plan.physical_blocks = 4;
    cache.engram_tokens.resize(2);
    cache.layers.resize(2);
    for (auto &layer : cache.layers)
        layer.raw_kv = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 4, 128, 2);
    auto &layer = cache.layers[0];
    layer.ratio = 2;
    layer.comp_kv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 256);
    layer.index_comp_kv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2, 256);
    layer.attn_compressor.state_kv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 2, 2);
    layer.attn_compressor.state_score = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 2, 2);
    layer.indexer_compressor.state_kv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 2);
    layer.indexer_compressor.state_score = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 2);
    auto *buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    assert(buffer);
    const std::vector<ggml_tensor *> planes{layer.raw_kv,
                                            cache.layers[1].raw_kv,
                                            layer.attn_compressor.state_kv,
                                            layer.attn_compressor.state_score,
                                            layer.indexer_compressor.state_kv,
                                            layer.indexer_compressor.state_score};
    for (size_t i = 0; i < planes.size(); ++i) {
        std::vector<unsigned char> values(ggml_nbytes(planes[i]),
                                          static_cast<unsigned char>(17 + i));
        ggml_backend_tensor_set(planes[i], values.data(), 0, values.size());
    }
    cache.engram_tokens[0].put(123, 777);
    const auto bytes = deepseek4_paged_prefix_state_bytes(cache);
    std::vector<unsigned char> saved(bytes);
    deepseek4_paged_prefix_save(cache, 0, saved.data(), saved.size());
    for (auto *plane : planes)
        ggml_backend_tensor_memset(plane, 0xCC, 0, ggml_nbytes(plane));
    cache.engram_tokens[0].reset();
    deepseek4_paged_prefix_restore(cache, 1, saved.data(), saved.size());
    assert(cache.engram_tokens[1].at(123) == 777 && cache.engram_tokens[0].at(123) == -1);
    for (size_t i = 0; i < planes.size(); ++i) {
        std::vector<unsigned char> actual(ggml_nbytes(planes[i]));
        ggml_backend_tensor_get(planes[i], actual.data(), 0, actual.size());
        for (size_t j = 0; j < actual.size(); ++j)
            assert(actual[j] == (j < planes[i]->nb[2] ? 0xCC : 17 + i));
    }
    // A partial-page fork copies compressed and indexer rows, preserving every
    // unrelated physical page and all slot-local rolling state.
    for (auto *plane : {layer.comp_kv, layer.index_comp_kv}) {
        std::vector<unsigned char> data(ggml_nbytes(plane));
        for (size_t i = 0; i < data.size(); ++i)
            data[i] = static_cast<unsigned char>(i / (64 * plane->nb[1]) + 40);
        ggml_backend_tensor_set(plane, data.data(), 0, data.size());
    }
    std::vector<unsigned char> scratch(deepseek4_paged_prefix_page_bytes(cache));
    deepseek4_paged_prefix_copy_page(cache, 0, 3, scratch.data(), scratch.size());
    for (auto *plane : {layer.comp_kv, layer.index_comp_kv}) {
        std::vector<unsigned char> data(ggml_nbytes(plane));
        ggml_backend_tensor_get(plane, data.data(), 0, data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            const auto page = i / (64 * plane->nb[1]);
            assert(data[i] == (page == 3 ? 40 : 40 + page));
        }
    }
    bool rejected = false;
    try {
        deepseek4_paged_prefix_restore(cache, 2, saved.data(), saved.size());
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
    // Import a cold staged prefix in two ranges: the second range must not
    // overwrite any compressed group already retained by a checkpoint.
    auto *source_ctx = ggml_init(params);
    assert(source_ctx);
    DeepSeek4Cache source;
    source.layers.resize(2);
    for (auto &entry : source.layers)
        entry.raw_kv = ggml_new_tensor_2d(source_ctx, GGML_TYPE_F16, 4, 128);
    auto &sl = source.layers[0];
    sl.comp_kv = ggml_new_tensor_2d(source_ctx, GGML_TYPE_F16, 4, 256);
    sl.index_comp_kv = ggml_new_tensor_2d(source_ctx, GGML_TYPE_F16, 2, 256);
    sl.attn_compressor.state_kv = ggml_new_tensor_2d(source_ctx, GGML_TYPE_F32, 8, 2);
    sl.attn_compressor.state_score = ggml_new_tensor_2d(source_ctx, GGML_TYPE_F32, 8, 2);
    sl.indexer_compressor.state_kv = ggml_new_tensor_2d(source_ctx, GGML_TYPE_F32, 4, 2);
    sl.indexer_compressor.state_score = ggml_new_tensor_2d(source_ctx, GGML_TYPE_F32, 4, 2);
    auto *source_buffer =
        ggml_backend_alloc_ctx_tensors_from_buft(source_ctx, ggml_backend_cpu_buffer_type());
    assert(source_buffer);
    source.buf = source_buffer;
    cache.buf = buffer;
    ggml_backend_buffer_clear(source_buffer, 0x33);
    ggml_backend_buffer_clear(buffer, 0xCC);
    source.engram_tokens.put(63, 999);
    sl.n_comp = sl.n_index_comp = 32;
    const int32_t blocks[]{2, 0};
    std::string error;
    assert(import_deepseek4_paged_slot_range(source, 0, 64, cache, 0, blocks, 2, error));
    for (auto *plane : {layer.comp_kv, layer.index_comp_kv})
        ggml_backend_tensor_memset(plane, 0x55, size_t(2 * 64) * plane->nb[1], 32 * plane->nb[1]);
    sl.n_comp = sl.n_index_comp = 80;
    source.engram_tokens.put(159, 888);
    assert(import_deepseek4_paged_slot_range(source, 64, 160, cache, 0, blocks, 2, error));
    for (auto *plane : {layer.comp_kv, layer.index_comp_kv}) {
        std::vector<unsigned char> data(ggml_nbytes(plane));
        ggml_backend_tensor_get(plane, data.data(), 0, data.size());
        for (size_t row = 0; row < 256; ++row)
            for (size_t byte = 0; byte < plane->nb[1]; ++byte) {
                const unsigned char expected = row >= 128 && row < 160                   ? 0x55
                                               : (row >= 160 && row < 192) || (row < 16) ? 0x33
                                                                                         : 0xCC;
                assert(data[row * plane->nb[1] + byte] == expected);
            }
    }
    assert(cache.engram_tokens[0].at(159) == 888);
    // Resume from permuted physical pages, including a partially filled page.
    // Every compressed row, raw ring, rolling compressor and Engram state must
    // survive; restoring raw KV alone is not a valid continuation.
    source.max_ctx = 512;
    ggml_backend_buffer_clear(source_buffer,0xEE);
    assert(export_deepseek4_paged_slot(cache,0,blocks,2,160,source,error));
    assert(source.cur_pos==160 && sl.n_comp==80 && sl.n_index_comp==80);
    assert(source.engram_tokens.at(159)==888);
    for (auto *plane : {sl.comp_kv,sl.index_comp_kv}) {
        std::vector<unsigned char> data(ggml_nbytes(plane));
        ggml_backend_tensor_get(plane,data.data(),0,data.size());
        for(size_t row=0;row<256;++row) for(size_t byte=0;byte<plane->nb[1];++byte)
            assert(data[row*plane->nb[1]+byte]==(row<32?0x55:row<80?0x33:0xEE));
    }
    for(auto *plane : {sl.raw_kv,sl.attn_compressor.state_kv,sl.attn_compressor.state_score,
            sl.indexer_compressor.state_kv,sl.indexer_compressor.state_score}) {
        std::vector<unsigned char> data(ggml_nbytes(plane));
        ggml_backend_tensor_get(plane,data.data(),0,data.size());
        for(auto value:data) assert(value==0x33);
    }
    assert(!export_deepseek4_paged_slot(cache,2,blocks,2,160,source,error));
    assert(!export_deepseek4_paged_slot(cache,0,blocks,1,160,source,error));
    const int32_t invalid_blocks[]{4,0};
    assert(!export_deepseek4_paged_slot(cache,0,invalid_blocks,2,160,source,error));
    // Full-page and compression-boundary residues, without model weights.
    for(int tokens : {1,2,3,63,64,65,127,128,129,159,160,255,256}) {
        assert(export_deepseek4_paged_slot(cache,0,blocks,2,tokens,source,error));
        assert(source.cur_pos==tokens && sl.n_comp==tokens/2 && sl.n_index_comp==tokens/2);
    }
    ggml_backend_buffer_free(source_buffer);
    ggml_free(source_ctx);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
