#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/deepseek4_paged_mtp.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include "deepseek4/paged_mtp_target_memory.h"
#include "ggml-cpu.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include <cassert>
#include <cstring>
#include <vector>
using namespace luce::common;
int main() {
    auto * ctx = ggml_init({ggml_tensor_overhead() * 32 + 4096, nullptr, true});
    assert(ctx);
    DeepSeek4PagedCache cache;
    cache.plan.slots = 2;
    cache.plan.max_ctx = 512;
    cache.plan.physical_blocks = 4;
    cache.engram_tokens.resize(2);
    cache.layers.resize(2);
    for (auto & layer : cache.layers) {
        layer.ratio = 2;
        layer.raw_kv = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 4, 128, 2);
        layer.comp_kv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 256);
        layer.index_comp_kv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2, 256);
        layer.attn_compressor.state_kv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 2, 2);
        layer.attn_compressor.state_score = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 2, 2);
    }
    // Match the real tensor producer's payloads to its metadata-only plan,
    // including the deliberately wider compressor state used by this fixture.
    std::vector<DeepSeek4LayerGeometry> geometry(2);
    for (auto &layer:geometry) {
        layer.ratio=2;layer.head_dim=4;layer.raw_rows=128;layer.has_comp=true;
        layer.comp_width=8;layer.comp_state_rows=2;layer.has_index=true;layer.index_dim=2;
    }
    cache.plan.ratios={2,2};
    cache.plan.raw_bytes=2*4*128*2*2;
    cache.plan.state_bytes=2*8*2*4*2*2;
    for (size_t rows:{1U,2U,5U})
        assert(plan_paged_mtp_rollback(cache.plan,geometry,sizeof(DeepSeek4EngramTokens),rows)==
               DeepSeek4PagedMtpRollback::required_bytes(cache,uint32_t(rows)));
    const size_t journal_images=plan_paged_mtp_journal_images(2,6,sizeof(ds41_sample_tail));
    assert(journal_images==4*2*(12*8+sizeof(ds41_sample_tail)));
    const auto rollback_plan=DeepSeek4PagedMtpRollback::required_bytes(cache,5);
    const PagedMtpTargetMemoryLayout without_journals(rollback_plan,5120,100,2,4,32);
    const PagedMtpTargetMemoryLayout with_journals(rollback_plan,5120,100,2,4,32,journal_images);
    assert(with_journals.journals==without_journals.journals);
    assert(with_journals.total>=without_journals.total+journal_images);
    auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    assert(buffer);
    const int32_t blocks[]{2, 0, 3, 1};
    // Cross the page/compressor boundary; only rows 191, 0 and 1 can change.
    for (uint32_t count : {1U, 2U, 5U}) {
        ggml_backend_buffer_clear(buffer, 0x37);
        cache.engram_tokens[0].put(126, 77);
        cache.engram_tokens[1].put(126, 88);
        std::vector<unsigned char> arena(DeepSeek4PagedMtpRollback::required_bytes(cache, count));
        DeepSeek4PagedMtpRollback rollback;
        rollback.save(cache, 0, 127, count, blocks, 4, arena.data(), arena.size());
        for (auto & layer : cache.layers) {
            ggml_backend_tensor_memset(layer.raw_kv, 0xAA, 0, layer.raw_kv->nb[2]);
            for (auto * state : {layer.attn_compressor.state_kv, layer.attn_compressor.state_score})
                ggml_backend_tensor_memset(state, 0xAA, 0, state->nb[2]);
            for (uint32_t t = 0; t < count; ++t) {
                const uint32_t pos = 127 + t;
                if ((pos + 1) % 2) continue;
                const size_t row = blocks[pos / 128] * 64 + (pos % 128) / 2;
                for (auto * plane : {layer.comp_kv, layer.index_comp_kv})
                    ggml_backend_tensor_memset(plane, 0xAA, row * plane->nb[1], plane->nb[1]);
            }
        }
        cache.engram_tokens[0].put(127, 99);
        rollback.restore(cache);
        assert(cache.engram_tokens[0].at(126) == 77);
        assert(cache.engram_tokens[1].at(126) == 88);
        for (auto & layer : cache.layers)
            for (auto * plane : {layer.raw_kv, layer.comp_kv, layer.index_comp_kv,
                                  layer.attn_compressor.state_kv, layer.attn_compressor.state_score}) {
                std::vector<unsigned char> actual(ggml_nbytes(plane));
                ggml_backend_tensor_get(plane, actual.data(), 0, actual.size());
                for (auto byte : actual) assert(byte == 0x37);
            }
        if (count > 1) {
            // The graph producer writes this same serialized image after each
            // lane. Emulate one accepted prefix with distinct live tensor data,
            // then verify that rejected emissions alone get their preimages.
            rollback.save(cache,0,127,count,blocks,4,arena.data(),arena.size());
            auto snapshots = rollback.snapshots(cache,count,std::make_shared<int>(1));
            for (auto &layer : cache.layers)
                for (auto *plane : {layer.raw_kv,layer.attn_compressor.state_kv,
                                     layer.attn_compressor.state_score})
                    ggml_backend_tensor_memset(plane,0x55,0,plane->nb[2]);
            cache.engram_tokens[0].put(127,91);
            deepseek4_paged_prefix_save(cache,0,snapshots.data,snapshots.stride);
            for (auto &layer : cache.layers) {
                ggml_backend_tensor_memset(layer.raw_kv,0xAA,0,layer.raw_kv->nb[2]);
                for (uint32_t t=0;t<count;++t) {
                    const uint32_t position=127+t;
                    if ((position+1)%2) continue;
                    const size_t row=blocks[position/128]*64+(position%128)/2;
                    for (auto *plane:{layer.comp_kv,layer.index_comp_kv})
                        ggml_backend_tensor_memset(plane,0xAA,row*plane->nb[1],plane->nb[1]);
                }
            }
            rollback.retain_prefix(cache,1,snapshots);
            assert(cache.engram_tokens[0].at(127)==91);
            for (auto &layer:cache.layers) {
                std::vector<unsigned char> raw(layer.raw_kv->nb[2]);
                ggml_backend_tensor_get(layer.raw_kv,raw.data(),0,raw.size());
                for (auto b:raw) assert(b==0x55);
                for (uint32_t t=0;t<count;++t) {
                    const uint32_t position=127+t;
                    if ((position+1)%2) continue;
                    const size_t row=blocks[position/128]*64+(position%128)/2;
                    for (auto *plane:{layer.comp_kv,layer.index_comp_kv}) {
                        std::vector<unsigned char> value(plane->nb[1]);
                        ggml_backend_tensor_get(plane,value.data(),row*plane->nb[1],value.size());
                        for(auto b:value) assert(b==(t==0?0xAA:0x37));
                    }
                }
            }
            rollback.restore(cache);
        }
        bool rejected = false;
        try { rollback.save(cache, 0, 127, count, blocks, 1, arena.data(), arena.size()); }
        catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected == (count > 1));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
