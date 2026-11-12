#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include "deepseek4/deepseek4_prefix_snapshot.h"
#include "ggml-cpu.h"
#include <cassert>
#include <array>
#include <cstring>
#include <vector>
using namespace luce::common;
static void chunk_transport() {
    auto *ctx=ggml_init({ggml_tensor_overhead()*8+4096,nullptr,true});
    assert(ctx);
    DeepSeek4PagedCache cache;
    cache.plan.physical_blocks=8;
    cache.plan.max_ctx=1024;
    cache.layers.resize(2);
    for(size_t i=0;i<2;++i) {
        auto &layer=cache.layers[i];layer.ratio=uint32_t(i+1);
        layer.comp_kv=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,3,8*128/layer.ratio);
        layer.index_comp_kv=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,2,8*128/layer.ratio);
    }
    auto *buffer=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());
    assert(buffer);
    for(auto &layer:cache.layers)for(auto *plane:{layer.comp_kv,layer.index_comp_kv}) {
        std::vector<uint8_t> data(ggml_nbytes(plane));
        for(size_t i=0;i<data.size();++i)data[i]=uint8_t(i*7+i/13+layer.ratio*11);
        ggml_backend_tensor_set(plane,data.data(),0,data.size());
    }
    const uint32_t source[]{6,2,7,0}, destination[]{5,1,3,4};
    const auto bytes=deepseek4_paged_prefix_chunk_bytes(cache);
    for(uint32_t tokens:{1u,127u,128u,129u,130u,255u,511u,512u}) {
        std::vector<uint8_t> packed(bytes,0xCC), restored(bytes,0xDD);
        deepseek4_paged_prefix_pack_chunk(cache,source,4,tokens,packed.data(),packed.size());
        size_t offset=0;
        for(auto &layer:cache.layers)for(auto *plane:{layer.comp_kv,layer.index_comp_kv}) {
            const size_t visible=tokens/layer.ratio, capacity=512/layer.ratio;
            std::vector<uint8_t> original(ggml_nbytes(plane));
            ggml_backend_tensor_get(plane,original.data(),0,original.size());
            for(size_t row=0;row<capacity;++row)for(size_t b=0;b<plane->nb[1];++b) {
                const size_t physical=source[row/(128/layer.ratio)]*(128/layer.ratio)+row%(128/layer.ratio);
                const auto expected=row<visible?original[physical*plane->nb[1]+b]:0;
                assert(packed[offset+row*plane->nb[1]+b]==expected);
            }
            offset+=capacity*plane->nb[1];
        }
        deepseek4_paged_prefix_unpack_chunk(cache,destination,4,tokens,packed.data(),packed.size());
        deepseek4_paged_prefix_pack_chunk(cache,destination,4,tokens,restored.data(),restored.size());
        assert(packed==restored); // Remapping cannot change canonical bytes.
    }
    auto rejects=[](auto operation){bool rejected=false;try{operation();}catch(const std::invalid_argument&){rejected=true;}assert(rejected);};
    std::vector<uint8_t> packet(bytes,0xAB);
    const auto untouched=packet;
    const uint32_t invalid[]{6,2,7,8}, aliases[]{5,5,3,4};
    rejects([&]{deepseek4_paged_prefix_pack_chunk(cache,invalid,4,512,packet.data(),bytes);});
    assert(packet==untouched); // Validate the last page before clearing output.
    rejects([&]{deepseek4_paged_prefix_pack_chunk(cache,source,3,512,packet.data(),bytes);});
    rejects([&]{deepseek4_paged_prefix_pack_chunk(cache,source,4,513,packet.data(),bytes);});
    rejects([&]{deepseek4_paged_prefix_pack_chunk(cache,source,4,1,packet.data(),bytes-1);});
    const auto allocation=ggml_backend_buffer_get_size(buffer);
    std::vector<uint8_t> before(allocation);
    std::memcpy(before.data(),ggml_backend_buffer_get_base(buffer),allocation);
    rejects([&]{deepseek4_paged_prefix_unpack_chunk(cache,invalid,4,512,packet.data(),bytes);});
    rejects([&]{deepseek4_paged_prefix_unpack_chunk(cache,aliases,4,512,packet.data(),bytes);});
    assert(std::memcmp(before.data(),ggml_backend_buffer_get_base(buffer),allocation)==0);
    cache.layers.back().ratio=3;
    rejects([&]{deepseek4_paged_prefix_pack_chunk(cache,source,4,512,packet.data(),bytes);});
    assert(packet==untouched);
    cache.layers.back().ratio=2;
    // The native disk frame keeps bounded rolling state and MTP features
    // alongside canonical chunks, independently of physical page placement.
    auto *snapshot_ctx=ggml_init({ggml_tensor_overhead()*8+4096,nullptr,true});assert(snapshot_ctx);
    auto feature_owner=std::make_shared<std::vector<float>>(24);
    for(size_t i=0;i<feature_owner->size();++i)(*feature_owner)[i]=float(i)*.25f;
    DeepSeek4PagedTargetFeatures features{126,4,6,feature_owner->data(),feature_owner};
    define_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,features);
    auto *snapshot_buffer=ggml_backend_alloc_ctx_tensors_from_buft(snapshot_ctx,ggml_backend_cpu_buffer_type());assert(snapshot_buffer);
    std::vector<uint8_t> rolling(deepseek4_paged_prefix_state_bytes(cache),0x42);
    pack_deepseek4_prefix_snapshot(snapshot_ctx,cache,source,4,130,rolling.data(),rolling.size(),features);
    DeepSeek4PrefixSnapshotView view;std::string error;
    assert(inspect_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,6,4,view,error));
    assert(!inspect_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,6,128,view,error));
    assert(inspect_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,6,4,view,error));
    assert(view.tokens==130&&view.chunk_count==1&&view.chunk_bytes==bytes);
    assert(view.feature_first==126&&view.feature_rows==4&&view.feature_columns==6);
    assert(std::memcmp(view.rolling_state,rolling.data(),rolling.size())==0);
    assert(std::memcmp(view.features,feature_owner->data(),24*sizeof(float))==0);
    std::vector<uint8_t> expected(bytes);
    deepseek4_paged_prefix_pack_chunk(cache,source,4,130,expected.data(),bytes);
    assert(std::memcmp(view.chunks,expected.data(),bytes)==0);
    cache.pool=std::make_unique<PagedKvPool>(8,1,128);
    PagedKvSequenceHandle running;
    assert(cache.pool->acquire_reserved(99,768,running)==PagedKvStatus::Ok);
    PagedKvPrefix imported;
    assert(materialize_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,6,4,imported,error)==PagedKvStatus::Ok);
    assert(imported.valid()&&cache.pool->active_sequence_count()==1);
    std::vector<uint8_t> imported_data(bytes);
    deepseek4_paged_prefix_pack_chunk(cache,imported.pages().data(),imported.pages().size(),130,imported_data.data(),bytes);
    assert(std::memcmp(view.chunks,imported_data.data(),bytes)==0);
    PagedKvPrefix waiting;
    assert(materialize_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,6,4,waiting,error)==PagedKvStatus::BlocksExhausted);
    assert(!waiting.valid());
    imported.reset();
    assert(cache.pool->release(running)==PagedKvStatus::Ok);
    assert(cache.pool->free_block_count()==8);
    auto *meta=ggml_get_tensor(snapshot_ctx,"ds41.prefix.v1.meta");assert(meta);
    int64_t header[9];std::memcpy(header,meta->data,sizeof(header));
    for(auto field:{0,1,3,4,5,6,7,8}) {
        auto damaged=std::array<int64_t,9>{};std::memcpy(damaged.data(),header,sizeof(header));++damaged[field];
        ggml_backend_tensor_set(meta,damaged.data(),0,sizeof(header));
        assert(!inspect_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,6,4,view,error));
        assert(!error.empty()&&view.tokens==0);
    }
    ggml_backend_tensor_set(meta,header,0,sizeof(header));
    assert(!inspect_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,0,128,view,error));
    assert(inspect_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,6,4,view,error));
    cache.layers[0].comp_kv->type=GGML_TYPE_BF16; // Same byte width, different numerics.
    assert(!inspect_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,6,4,view,error));
    cache.layers[0].comp_kv->type=GGML_TYPE_F16;
    ggml_new_tensor_1d(snapshot_ctx,GGML_TYPE_I8,1);
    assert(!inspect_deepseek4_prefix_snapshot(snapshot_ctx,cache,130,6,4,view,error));
    ggml_backend_buffer_free(snapshot_buffer);ggml_free(snapshot_ctx);
    auto *plain_ctx=ggml_init({ggml_tensor_overhead()*8+4096,nullptr,true});assert(plain_ctx);
    define_deepseek4_prefix_snapshot(plain_ctx,cache,512,{});
    auto *plain_buffer=ggml_backend_alloc_ctx_tensors_from_buft(plain_ctx,ggml_backend_cpu_buffer_type());assert(plain_buffer);
    pack_deepseek4_prefix_snapshot(plain_ctx,cache,source,4,512,rolling.data(),rolling.size(),{});
    assert(inspect_deepseek4_prefix_snapshot(plain_ctx,cache,512,0,128,view,error));
    assert(!inspect_deepseek4_prefix_snapshot(plain_ctx,cache,512,6,128,view,error));
    ggml_backend_buffer_free(plain_buffer);ggml_free(plain_ctx);
    auto *multi_ctx=ggml_init({ggml_tensor_overhead()*8+4096,nullptr,true});assert(multi_ctx);
    const uint32_t multi_pages[]{6,2,7,0,5};
    define_deepseek4_prefix_snapshot(multi_ctx,cache,640,{});
    auto *multi_buffer=ggml_backend_alloc_ctx_tensors_from_buft(multi_ctx,ggml_backend_cpu_buffer_type());assert(multi_buffer);
    pack_deepseek4_prefix_snapshot(multi_ctx,cache,multi_pages,5,640,rolling.data(),rolling.size(),{});
    assert(inspect_deepseek4_prefix_snapshot(multi_ctx,cache,640,0,128,view,error));
    assert(view.chunk_count==2);
    deepseek4_paged_prefix_pack_chunk(cache,multi_pages,5,512,expected.data(),bytes);
    assert(std::memcmp(view.chunks,expected.data(),bytes)==0);
    deepseek4_paged_prefix_pack_chunk(cache,multi_pages+4,1,128,expected.data(),bytes);
    assert(std::memcmp(view.chunks+bytes,expected.data(),bytes)==0);
    ggml_backend_buffer_free(multi_buffer);ggml_free(multi_ctx);
    ggml_backend_buffer_free(buffer);ggml_free(ctx);
}
int main() {
    chunk_transport();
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
