// New GGML operator integration against the engine's existing all-cold FFN.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
static void check(int dim,int inter) {
    constexpr int experts=6,routes=6;
    auto backend=ggml_backend_cuda_init(0);assert(backend);
    ggml_init_params params{};params.mem_size=128*ggml_tensor_overhead()+ggml_graph_overhead_custom(128,false);params.no_alloc=true;
    auto ctx=ggml_init(params);assert(ctx);
    auto gate=ggml_new_tensor_3d(ctx,GGML_TYPE_IQ2_XXS,dim,inter,experts);
    auto up=ggml_new_tensor_3d(ctx,GGML_TYPE_IQ2_XXS,dim,inter,experts);
    auto down=ggml_new_tensor_3d(ctx,GGML_TYPE_Q2_K,inter,dim,experts);
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,1);
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,routes,1);
    auto weights=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,routes,1);
    auto shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,1);
    auto pointers=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,experts,6);
    auto formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,experts);
    auto flat=ggml_reshape_3d(ctx,x,dim,1,1);
    auto g=ggml_mul_mat_id(ctx,gate,flat,ids);auto u=ggml_mul_mat_id(ctx,up,flat,ids);
    auto hidden=ggml_swiglu_ds4_split(ctx,g,u,10.f);
    auto result=ggml_mul_mat_id(ctx,down,hidden,ids);
    auto reference=ggml_ds4_moe_fused_combine_shared(ctx,result,weights,shared);
    auto mixed=ggml_ds41_adaptive_ffn(ctx,x,ids,weights,pointers,formats,shared,inter,10.f);
    assert(ggml_backend_supports_op(backend,mixed));
    auto graph=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(graph,reference);ggml_build_forward_expand(graph,mixed);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
    std::mt19937 rng(4951017);
    for(auto tensor:{gate,up,down}){
        std::vector<uint8_t> bytes(ggml_nbytes(tensor));for(auto&v:bytes)v=uint8_t(rng());
        const auto block_size=ggml_type_size(tensor->type);
        for(size_t off=0;off<bytes.size();off+=block_size){
            auto d=ggml_fp32_to_fp16(.004f);
            if(tensor->type==GGML_TYPE_IQ2_XXS)std::memcpy(bytes.data()+off,&d,2);
            else{std::memcpy(bytes.data()+off+block_size-4,&d,2);std::memcpy(bytes.data()+off+block_size-2,&d,2);}
        }
        ggml_backend_tensor_set(tensor,bytes.data(),0,bytes.size());
    }
    std::vector<uint64_t> table(6*experts,0);
    for(int j=0;j<3;++j){auto tensor=j==0?gate:j==1?up:down;
        for(int e=0;e<experts;++e)table[j*experts+e]=reinterpret_cast<uintptr_t>(tensor->data)+size_t(e)*tensor->nb[2];}
    ggml_backend_tensor_set(pointers,table.data(),0,table.size()*8);
    std::vector<uint8_t> fmts(experts,16);ggml_backend_tensor_set(formats,fmts.data(),0,fmts.size());
    std::normal_distribution<float> normal(0,.1f);std::vector<float> input(dim),s(dim);
    for(auto&v:input)v=normal(rng);for(auto&v:s)v=normal(rng);
    ggml_backend_tensor_set(x,input.data(),0,input.size()*4);ggml_backend_tensor_set(shared,s.data(),0,s.size()*4);
    std::vector<int32_t> selected{0,1,2,3,4,5};std::vector<float> route{0.f,.08f,.11f,.19f,.23f,.39f};
    ggml_backend_tensor_set(ids,selected.data(),0,selected.size()*4);ggml_backend_tensor_set(weights,route.data(),0,route.size()*4);
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    std::vector<float> expected(dim),actual(dim);
    ggml_backend_tensor_get(reference,expected.data(),0,dim*4);ggml_backend_tensor_get(mixed,actual.data(),0,dim*4);
    double squared=0,denominator=0,max_abs=0;
    for(int i=0;i<dim;++i){assert(std::isfinite(actual[i])&&std::isfinite(expected[i]));double delta=double(actual[i])-expected[i];squared+=delta*delta;denominator+=double(expected[i])*expected[i];max_abs=std::max(max_abs,std::abs(delta));}
    const double nmse=squared/std::max(denominator,1e-30);
    std::cout<<"mixed GGML all-cold vs canonical FFN dim="<<dim<<" inter="<<inter<<" NMSE="<<nmse<<" max_abs="<<max_abs<<std::endl;
    assert(nmse<1e-6);
    // Reused graph, duplicate IDs and zero-weight slots must remain finite.
    selected={4,1,4,0,1,5};ggml_backend_tensor_set(ids,selected.data(),0,selected.size()*4);
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(reference,expected.data(),0,dim*4);ggml_backend_tensor_get(mixed,actual.data(),0,dim*4);
    squared=0;denominator=0;
    for(int i=0;i<dim;++i){assert(std::isfinite(actual[i]));double d=double(actual[i])-expected[i];squared+=d*d;denominator+=double(expected[i])*expected[i];}
    assert(squared/std::max(denominator,1e-30)<1e-6);
    ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
    std::cout<<"PASS GGML adaptive whole-FFN allocation/dispatch/weighting/shared/reused graph\n";
}
int main(){check(256,256);check(5120,2304);}
