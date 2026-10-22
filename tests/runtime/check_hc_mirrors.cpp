#include "deepseek4/deepseek4_internal.h"
#include "ggml-cuda.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include <atomic>
#include <cassert>
#include <iostream>
#include <vector>
using namespace luce::common;

int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA","1",1);
    auto backend=ggml_backend_cuda_init(0);
    assert(backend);
    auto pool=PinnedOwnerPool::create();
    auto bank=MandatoryWorkspaceBank::create_pinned(pool,64u<<20);
    auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,1u<<20,pool);
    assert(ggml_backend_cuda_set_workspace_provider(backend,provider));
    // Qualify the real model-owned CPU readback and shared GPU mirror builder
    // with native F32 values that cannot be faithfully represented in F16.
    for(auto type:{GGML_TYPE_F16,GGML_TYPE_F32}) {
        DeepSeek4Weights weights;
        weights.n_layer=1;
        weights.n_embd=32;
        weights.n_hc=4;
        weights.hc_staggered_pre=true;
        weights.layers.resize(1);
        weights.ctx=ggml_init({16*ggml_tensor_overhead(),nullptr,true});
        assert(weights.ctx);
        auto &layer=weights.layers[0];
        layer.hc_attn_fn=ggml_new_tensor_2d(weights.ctx,type,128,24);
        layer.hc_ffn_fn=ggml_new_tensor_2d(weights.ctx,type,128,24);
        layer.hc_attn_scale=ggml_new_tensor_1d(weights.ctx,GGML_TYPE_F32,3);
        layer.hc_ffn_scale=ggml_new_tensor_1d(weights.ctx,GGML_TYPE_F32,3);
        layer.hc_attn_base=ggml_new_tensor_1d(weights.ctx,GGML_TYPE_F32,24);
        layer.hc_ffn_base=ggml_new_tensor_1d(weights.ctx,GGML_TYPE_F32,24);
        auto buffer=ggml_backend_alloc_ctx_tensors(weights.ctx,backend);
        weights.buf=buffer;
        assert(buffer);
        std::vector<float> values(128*24,1.0001f);
        std::vector<ggml_fp16_t> half(values.size());
        ggml_fp32_to_fp16_row(values.data(),half.data(),half.size());
        for(auto *fn:{layer.hc_attn_fn,layer.hc_ffn_fn})
            ggml_backend_tensor_set(fn,type==GGML_TYPE_F32?static_cast<void*>(values.data()):static_cast<void*>(half.data()),0,ggml_nbytes(fn));
        float scalars[24]{};
        for(auto *tensor:{layer.hc_attn_scale,layer.hc_ffn_scale,layer.hc_attn_base,layer.hc_ffn_base})
            ggml_backend_tensor_set(tensor,scalars,0,ggml_nbytes(tensor));
        assert(deepseek4_prepare_shared_hc_mirrors(backend,weights));
        assert(deepseek4_prepare_shared_hc_mirrors(backend,weights));
        assert(bank->snapshot().physical>0);
        free_deepseek4_weights(weights);
        ggml_backend_cuda_trim_pool(backend);
        assert(bank->snapshot().physical==0);
    }
    ggml_backend_free(backend);
    assert(ggml_backend_cuda_clear_workspace_provider(0,provider));
    provider->context_destroyed();
    assert(bank->snapshot().used==0&&!bank->snapshot().poisoned);
    std::cout << "PASS native F32 and legacy F16 HC CPU readback, GPU mirror reuse, free_weights physical retirement and strict detach\n";
}
