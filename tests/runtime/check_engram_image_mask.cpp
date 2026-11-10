#include "deepseek4/deepseek4_engram.h"
#include "deepseek4/deepseek4_internal.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

// Exercise the complete Engram apply graph with identical affine values stored
// as either F32 or native checkpoint BF16. Bypass only the independent GEMM.
static std::vector<float> evaluate(ggml_backend_t backend, ggml_type type, bool masked) {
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
    auto *mask=masked ? ggml_new_tensor_3d(ctx,GGML_TYPE_F32,1,1,rows) : nullptr;
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    assert(buffer);
    std::vector<float> affine(width*copies), hidden(width*copies*rows), projected(width*(copies+1)*rows);
    for(size_t i=0;i<affine.size();++i) affine[i]=float(int(i%9)-4)*.125f;
    for(size_t i=0;i<hidden.size();++i) hidden[i]=float(int(i%23)-11)*.0625f;
    for(size_t i=0;i<projected.size();++i) projected[i]=float(int(i%23)-11)*.125f;
    std::vector<ggml_bf16_t> bf16(affine.size());
    ggml_fp32_to_bf16_row_ref(affine.data(),bf16.data(),affine.size());
    for(auto *tensor:{layer.engram_q,layer.engram_k})
        ggml_backend_tensor_set(tensor,type==GGML_TYPE_F32?static_cast<void*>(affine.data()):static_cast<void*>(bf16.data()),0,ggml_nbytes(tensor));
    ggml_backend_tensor_set(h,hidden.data(),0,ggml_nbytes(h));
    ggml_backend_tensor_set(kv,projected.data(),0,ggml_nbytes(kv));
    const float mask_values[3]={1,0,1};
    if(mask) ggml_backend_tensor_set(mask,mask_values,0,sizeof(mask_values));
    auto *out=deepseek4_build_engram_apply(ctx,h,keys,layer,width,copies,1e-6f,nullptr,kv,mask);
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
static void runner_check(ggml_backend_t backend) {
    using namespace luce::common;
    constexpr int width=8,copies=4,rows=520,keywidth=32;
    auto *ctx=ggml_init({128*ggml_tensor_overhead(),nullptr,true});
    DeepSeek4Layer layer{};
    layer.engram_wkv=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,keywidth,width*(copies+1));
    layer.engram_q=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,copies);
    layer.engram_k=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,copies);
    auto *device=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width*copies,rows);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend); assert(buffer);
    std::vector<float> projection(keywidth*width*(copies+1)),affine(width*copies,1),keys(keywidth*rows),initial(width*copies*rows);
    for(size_t i=0;i<projection.size();++i) projection[i]=float(int(i%19)-9)*.03125f;
    for(size_t i=0;i<keys.size();++i) keys[i]=float(int(i%13)-6)*.125f;
    for(size_t i=0;i<initial.size();++i) initial[i]=float(int(i%17)-8)*.0625f;
    ggml_backend_tensor_set(layer.engram_wkv,projection.data(),0,projection.size()*4);
    for(auto *t:{layer.engram_q,layer.engram_k}) ggml_backend_tensor_set(t,affine.data(),0,affine.size()*4);
    const luce::vision::TokenSpan spans[]={{100,100,356,356},{400,400,410,410}};
    const luce::vision::ImageSpanView images{spans,2};
    DeepSeek4EngramApplyRunner runner;
    auto reference=initial,host=initial,device_result=initial;
    assert(runner.run(backend,layer,width,copies,1e-6f,reference.data(),keys.data(),rows));
    assert(runner.run(backend,layer,width,copies,1e-6f,host.data(),keys.data(),rows,images,100));
    ggml_backend_tensor_set(device,initial.data(),0,initial.size()*4);
    assert(runner.run_device(backend,layer,width,copies,1e-6f,device,keys.data(),rows,nullptr,images,100));
    ggml_backend_tensor_get(device,device_result.data(),0,device_result.size()*4);
    for(size_t i=0;i<initial.size();++i) {
        const bool image=luce::vision::image_block_at(images,100+i/(width*copies));
        const float expected=image?initial[i]:reference[i];
        assert(host[i]==expected && device_result[i]==expected);
    }
    runner.release();
    ggml_backend_buffer_free(buffer);ggml_free(ctx);
}

int main() {
    auto backend=ggml_backend_cpu_init();
    assert(backend);
    ggml_backend_cpu_set_n_threads(backend,1);
    const auto reference=evaluate(backend,GGML_TYPE_F32,false);
    for(auto type:{GGML_TYPE_F32,GGML_TYPE_BF16}) {
        const auto actual=evaluate(backend,type,true);
        assert(reference.size()==actual.size());
        for(size_t i=0;i<actual.size();++i) {
            const size_t row=i/(32*4);
            const float hidden=float(int(i%23)-11)*.0625f;
            if(row==1) assert(actual[i]==hidden);
            else assert(actual[i]==reference[i]);
        }
    }
    runner_check(backend);
    ggml_backend_free(backend);
    std::cout << "PASS image Engram residual unchanged; text rows bit-identical, F32/BF16 affine\n";
}
