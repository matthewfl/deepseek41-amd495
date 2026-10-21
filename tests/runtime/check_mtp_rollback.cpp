// Actual 64K-position KV-ring rejection using the pre-admitted pinned arena.
// No model weights or complete KV snapshots are loaded/copied for rollback.
#include "deepseek4/deepseek4_dspark.h"
#include "common/pinned_mtp_rollback.h"
#include "ggml-cuda.h"
#include <cassert>
#include <iostream>
#include <vector>
using namespace luce::common;
int main() {
    auto backend=ggml_backend_cuda_init(0);
    assert(backend);
    auto *context=ggml_init({4*ggml_tensor_overhead(),nullptr,true});
    constexpr int width=16, rows=65536, first=65533, proposed=5, accepted=2;
    DeepSeek4Cache cache;
    cache.layers.resize(1);
    cache.layers[0].raw_kv=ggml_new_tensor_2d(context,GGML_TYPE_F32,width,rows);
    cache.layers[0].attn_compressor.state_kv=
        ggml_new_tensor_2d(context,GGML_TYPE_F32,width,128);
    auto buffer=ggml_backend_alloc_ctx_tensors(context,backend);
    assert(buffer);
    std::vector<float> raw(size_t(width)*rows), compressor(size_t(width)*128,2.f);
    for(size_t i=0;i<raw.size();++i)raw[i]=float(i%97)*.03125f;
    ggml_backend_tensor_set(cache.layers[0].raw_kv,raw.data(),0,raw.size()*4);
    ggml_backend_tensor_set(cache.layers[0].attn_compressor.state_kv,
                            compressor.data(),0,compressor.size()*4);
    auto arena=std::make_shared<PinnedMtpRollback>(1u<<20);
    {
        DeepSeek4SpecRollback rollback;
        rollback.pinned_allocator=[arena](ggml_context *ctx){return arena->allocate_context(ctx);};
        deepseek4_spec_rollback_save(cache,rollback,first,proposed,backend,true);
        ggml_backend_synchronize(backend);
        assert(rollback.uses_pinned_copy && !rollback.uses_device_copy);
        assert(ggml_backend_buffer_get_size(rollback.pinned_buf)<8192);
        std::vector<float> changed(width,7.f);
        for(int i=0;i<proposed;++i) {
            ggml_backend_tensor_set(cache.layers[0].raw_kv,changed.data(),
                size_t((first+i)%rows)*width*4,width*4);
            ggml_backend_tensor_set(cache.layers[0].attn_compressor.state_kv,
                changed.data(),size_t((first+i)%128)*width*4,width*4);
        }
        DeepSeek4Weights weights;
        weights.compress_ratios={128};
        deepseek4_spec_rollback_apply(rollback,weights,cache,first+accepted,false);
        ggml_backend_synchronize(backend);
        std::vector<float> actual(raw.size()), state(compressor.size());
        ggml_backend_tensor_get(cache.layers[0].raw_kv,actual.data(),0,actual.size()*4);
        ggml_backend_tensor_get(cache.layers[0].attn_compressor.state_kv,state.data(),0,state.size()*4);
        for(int i=0;i<accepted;++i)
            for(int d=0;d<width;++d) {
                raw[size_t((first+i)%rows)*width+d]=7.f;
                compressor[size_t((first+i)%128)*width+d]=7.f;
            }
        assert(actual==raw && state==compressor);
        assert(cache.cur_pos==first+accepted && cache.layers[0].n_comp==(first+accepted)/128);
    }
    // The same physical arena is reusable once the first rollback retires.
    auto *probe=ggml_init({2*ggml_tensor_overhead(),nullptr,true});
    ggml_new_tensor_1d(probe,GGML_TYPE_I8,4096);
    auto lease=arena->allocate_context(probe);
    assert(lease);
    ggml_backend_buffer_free(lease);ggml_free(probe);
    ggml_backend_buffer_free(buffer);ggml_free(context);ggml_backend_free(backend);
    std::cout << "PASS bounded pinned MTP rollback at64K: accepted rows kept, rejected rows restored, arena reused\n";
}
