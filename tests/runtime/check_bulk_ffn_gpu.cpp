// Random-data differential test of grouped mixed-codec FFN against independent
// one-token dispatch. The production operator never falls back to token GEMVs.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-ds41-bulk.h"
#include <hip/hip_runtime.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

int main(int argc,char **argv) {
    const int d=argc>1?std::atoi(argv[1]):256;
    const int h=argc>2?std::atoi(argv[2]):256;
    const int t=argc>3?std::atoi(argv[3]):128;
    constexpr int e=8,r=6;
    const int reference_tokens=d==256?t:16;
    assert(d>0&&h>0&&t>=reference_tokens);
    auto backend=ggml_backend_cuda_init(0);
    if (!backend) return 77;
    ggml_init_params params{128*ggml_tensor_overhead()+ggml_graph_overhead_custom(128,false),nullptr,true};
    auto ctx=ggml_init(params);
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,t);
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,r,t);
    auto routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,r,t);
    auto shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,t);
    auto ptr=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,e,6);
    auto format=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,e);
    auto bulk=ggml_ds41_bulk_ffn(ctx,x,ids,routing,ptr,format,shared,h,10.f);

    auto one_x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,1);
    auto one_ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,r,1);
    auto one_routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,r,1);
    auto one_shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,1);
    auto one=ggml_ds41_adaptive_ffn(ctx,one_x,one_ids,one_routing,ptr,format,one_shared,h,10.f);
    auto graph=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(graph,bulk);
    auto reference=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(reference,one);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    assert(buffer);
    std::mt19937 random(495);
    std::vector<void*> allocations;
    std::vector<uint64_t> table(e*6);
    std::vector<float> inputs(d*t),shared_values(d*t),weights(r*t);
    std::vector<int32_t> selected(r*t);
    for(auto &v:inputs) v=(int(random()%2001)-1000)*.0005f;
    for(auto &v:shared_values) v=0.f;
    for(int token=0;token<t;++token) for(int route=0;route<r;++route) {
        selected[token*r+route]=(token+route)%e;
        weights[token*r+route]=route==5?0.f:.2f;
    }
    auto upload=[&](const std::vector<unsigned char>& bytes) {
        void *p=nullptr;
        assert(hipMalloc(&p,bytes.size())==hipSuccess);
        assert(hipMemcpy(p,bytes.data(),bytes.size(),hipMemcpyHostToDevice)==hipSuccess);
        allocations.push_back(p); return uint64_t(reinterpret_cast<uintptr_t>(p));
    };
    // Every expert has native FP4 and compact IQ2/Q2 representations, independently
    // generated. Switching codecs must immediately use the pointer table supplied.
    std::vector<uint64_t> native(e*6),compact(e*6);
    for(int expert=0;expert<e;++expert) for(int slot=0;slot<3;++slot) {
        std::vector<unsigned char> fp4(d*h/2),scales(d*h/32,121);
        for(auto &v:fp4) v=static_cast<unsigned char>(random());
        native[slot*e+expert]=upload(fp4);
        native[(slot+3)*e+expert]=upload(scales);
        auto type=slot==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;
        std::vector<unsigned char> quant(ggml_row_size(type,d)*h);
        for(auto &v:quant) v=static_cast<unsigned char>(random());
        auto scale=ggml_fp32_to_fp16(.002f);
        auto block=ggml_type_size(type);
        for(size_t at=0;at<quant.size();at+=block) {
            size_t offset=slot==2?block-4:0;
            std::memcpy(quant.data()+at+offset,&scale,2);
            if(slot==2)std::memcpy(quant.data()+at+block-2,&scale,2);
        }
        compact[slot*e+expert]=upload(quant);
    }
    ggml_backend_tensor_set(x,inputs.data(),0,inputs.size()*4);
    ggml_backend_tensor_set(shared,shared_values.data(),0,shared_values.size()*4);
    ggml_backend_tensor_set(ids,selected.data(),0,selected.size()*4);
    ggml_backend_tensor_set(routing,weights.data(),0,weights.size()*4);
    for(int scenario=0;scenario<3;++scenario) {
      for(int policy : (argc>4 && std::atoi(argv[4])==-1 ? std::vector<int>{128,65,96} : std::vector<int>{argc>4?std::atoi(argv[4]):0})) {
        bulk->op_params[GGML_DS41_BULK_TILE_POLICY_PARAM] = policy;
        std::vector<uint8_t> formats(e);
        for(int expert=0;expert<e;++expert) {
            bool fp4=scenario==0||(scenario==2&&expert%2==0);
            formats[expert]=fp4?4:16;
            for(int slot=0;slot<6;++slot)table[slot*e+expert]=(fp4?native:compact)[slot*e+expert];
        }
        ggml_backend_tensor_set(ptr,table.data(),0,table.size()*8);
        ggml_backend_tensor_set(format,formats.data(),0,formats.size());
        assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        auto start=std::chrono::steady_clock::now();
        for(int repeat=0;repeat<5;++repeat)assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        const double milliseconds=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/5;
        std::vector<float> actual(d*t),expected(d*t);
        ggml_backend_tensor_get(bulk,actual.data(),0,actual.size()*4);
        for(int token=0;token<reference_tokens;++token) {
            ggml_backend_tensor_set(one_x,inputs.data()+token*d,0,d*4);
            ggml_backend_tensor_set(one_shared,shared_values.data()+token*d,0,d*4);
            ggml_backend_tensor_set(one_ids,selected.data()+token*r,0,r*4);
            ggml_backend_tensor_set(one_routing,weights.data()+token*r,0,r*4);
            assert(ggml_backend_graph_compute(backend,reference)==GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(one,expected.data()+token*d,0,d*4);
        }
        double error=0,energy=0;
        for(size_t i=0;i<size_t(d)*reference_tokens;++i) {
            assert(std::isfinite(actual[i])&&std::isfinite(expected[i]));
            error+=std::pow(double(actual[i])-expected[i],2);
            energy+=double(expected[i])*expected[i];
        }
        double nmse=error/std::max(energy,1e-20);
        std::cout<<"scenario="<<scenario<<" threshold="<<ggml_ds41_bulk_big_threshold(policy)<<" ms="<<milliseconds<<" NMSE="<<nmse<<std::endl;
        // WMMA accumulation and compact BF16 input differ from GEMV accumulation;
        // this is a numerical error screen, not a bitwise identity assertion.
        assert(nmse<.002);
      }
    }
    ggml_backend_synchronize(backend);
    for(auto p:allocations)assert(hipFree(p)==hipSuccess);
    ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
}
