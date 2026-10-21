#include "deepseek4/deepseek4_engram.h"
#include "deepseek4/deepseek4_internal.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

// Exercise the complete Engram apply graph with identical affine values stored
// as either F32 or native checkpoint BF16. Bypass only the independent GEMM.
static std::vector<float> evaluate(ggml_backend_t backend, ggml_type type) {
    using namespace luce::common;
    constexpr int width=32, copies=4, rows=3;
    ggml_init_params params{128*ggml_tensor_overhead()+ggml_graph_overhead_custom(128,false),nullptr,true};
    auto *ctx=ggml_init(params);
    DeepSeek4Layer layer{};
    layer.engram_wkv=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,32,width*(copies+1));
    layer.engram_q=ggml_new_tensor_2d(ctx,type,width,copies);
    layer.engram_k=ggml_new_tensor_2d(ctx,type,width,copies);
    auto *h=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,copies,rows);
    auto *keys=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,32,rows);
    auto *kv=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width*(copies+1),rows);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    assert(buffer);
    std::vector<float> affine(width*copies), hidden(width*copies*rows), projected(width*(copies+1)*rows);
    for(size_t i=0;i<affine.size();++i) affine[i]=float(int(i%9)-4)*.125f;
    for(size_t i=0;i<hidden.size();++i) hidden[i]=float(int(i%23)-11)*.0625f;
    for(size_t i=0;i<projected.size();++i) projected[i]=float(int(i%17)-8)*.125f;
    std::vector<ggml_bf16_t> bf16(affine.size());
    ggml_fp32_to_bf16_row_ref(affine.data(),bf16.data(),affine.size());
    for(auto *tensor:{layer.engram_q,layer.engram_k})
        ggml_backend_tensor_set(tensor,type==GGML_TYPE_F32?static_cast<void*>(affine.data()):static_cast<void*>(bf16.data()),0,ggml_nbytes(tensor));
    ggml_backend_tensor_set(h,hidden.data(),0,ggml_nbytes(h));
    ggml_backend_tensor_set(kv,projected.data(),0,ggml_nbytes(kv));
    auto *out=deepseek4_build_engram_apply(ctx,h,keys,layer,width,copies,1e-6f,nullptr,kv);
    auto *graph=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(graph,out);
    auto allocator=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(ggml_gallocr_alloc_graph(allocator,graph));
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    std::vector<float> result(hidden.size());
    ggml_backend_tensor_get(out,result.data(),0,result.size()*sizeof(float));
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}
int main() {
    auto backend=ggml_backend_cuda_init(0);
    assert(backend);
    const auto reference=evaluate(backend,GGML_TYPE_F32);
    const auto actual=evaluate(backend,GGML_TYPE_BF16);
    assert(reference.size()==actual.size());
    for(size_t i=0;i<actual.size();++i) {
        assert(std::isfinite(actual[i]));
        assert(std::abs(actual[i]-reference[i])<1e-6f);
    }
    ggml_backend_free(backend);
    std::cout << "PASS native BF16 Engram affine storage matches F32 execution reference\n";
}
