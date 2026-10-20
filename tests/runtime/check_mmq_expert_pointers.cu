// Valid ordinary GGML leaves; alternate expert payloads are independent GPU allocations.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "common.cuh"
#include "mmq.cuh"
#include <cassert>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
extern "C" size_t ggml_backend_cuda_get_mmq_launch_count(void);
static void run(int rows,int tokens) {
    constexpr int k=256,e=64,used=2;
    auto backend=ggml_backend_cuda_init(0);assert(backend);
    ggml_init_params p{};p.mem_size=ggml_tensor_overhead()*64+ggml_graph_overhead_custom(64,false);p.no_alloc=true;
    auto context=ggml_init(p);assert(context);
    auto x=ggml_new_tensor_3d(context,GGML_TYPE_F32,k,1,tokens);
    auto ids=ggml_new_tensor_2d(context,GGML_TYPE_I32,used,tokens);
    ggml_tensor*w[3],*y[3];auto graph=ggml_new_graph_custom(context,64,false);
    for(int j=0;j<3;++j){
        w[j]=ggml_new_tensor_3d(context,j==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS,k,rows,e);
        y[j]=ggml_mul_mat_id(context,w[j],x,ids);ggml_build_forward_expand(graph,y[j]);
    }
    auto buffer=ggml_backend_alloc_ctx_tensors(context,backend);assert(buffer);
    ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(495);std::normal_distribution<float> random(0,.02);
    std::vector<float> input(size_t(k)*tokens);for(auto&v:input)v=random(rng);
    std::vector<int32_t> routes(size_t(used)*tokens);for(int t=0;t<tokens;++t)for(int s=0;s<used;++s)routes[size_t(t)*used+s]=(3*t+s)%e;
    std::array<std::vector<uint8_t>,3> original,shuffled;
    for(int j=0;j<3;++j){
        original[j].resize(ggml_nbytes(w[j]));for(auto&v:original[j])v=uint8_t(rng());
        const size_t block=ggml_type_size(w[j]->type);
        for(size_t off=0;off<original[j].size();off+=block){
            uint16_t scale=0x3000;
            if(j<2)memcpy(original[j].data()+off,&scale,2);
            else{memcpy(original[j].data()+off+block-4,&scale,2);memcpy(original[j].data()+off+block-2,&scale,2);}
        }
        ggml_backend_tensor_set(w[j],original[j].data(),0,original[j].size());
        shuffled[j].resize(original[j].size());
        for(int expert=0;expert<e;++expert){
            int source=(expert*(j==1?5:1)+(j+1))%e;
            memcpy(shuffled[j].data()+size_t(expert)*w[j]->nb[2],original[j].data()+size_t(source)*w[j]->nb[2],w[j]->nb[2]);
        }
    }
    ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
    ggml_backend_tensor_set(ids,routes.data(),0,routes.size()*4);
    auto execute=[&]{
        auto launches=ggml_backend_cuda_get_mmq_launch_count();
        assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
        assert(ggml_backend_cuda_get_mmq_launch_count()>launches);
        std::vector<float> out(size_t(3)*rows*used*tokens);
        for(int j=0;j<3;++j)ggml_backend_tensor_get(y[j],out.data()+size_t(j)*rows*used*tokens,0,size_t(rows)*used*tokens*4);
        return out;
    };
    auto baseline=execute();
    double error=0,power=0;std::vector<float> decoded(k);
    for(int j=0;j<3;++j)for(int t=0;t<tokens;++t)for(int slot=0;slot<used;++slot)for(int row=0;row<rows;++row){
        const auto*data=original[j].data()+size_t(routes[size_t(t)*used+slot])*w[j]->nb[2]+size_t(row)*w[j]->nb[1];
        ggml_get_type_traits(w[j]->type)->to_float(data,decoded.data(),k);
        double expected=0;for(int i=0;i<k;++i)expected+=double(decoded[i])*input[size_t(t)*k+i];
        double diff=baseline[size_t(j)*rows*used*tokens+(size_t(t)*used+slot)*rows+row]-expected;
        error+=diff*diff;power+=expected*expected;
    }
    assert(error/power<.001);
    for(int j=0;j<3;++j)ggml_backend_tensor_set(w[j],shuffled[j].data(),0,shuffled[j].size());
    auto expected=execute();
    for(int j=0;j<3;++j){ggml_backend_tensor_set(w[j],original[j].data(),0,original[j].size());assert(ggml_cuda_ds41_register_expert_pointers(w[j]->data,w[j]->nb[2],e));}
    assert(execute()==baseline); // Identity tables, default arithmetic unchanged.
    std::vector<void*> owners;std::vector<uintptr_t> host(size_t(3)*e);
    for(int j=0;j<3;++j)for(int expert=0;expert<e;++expert){
        void*ptr=nullptr;assert(hipMalloc(&ptr,w[j]->nb[2]+4096)==hipSuccess);
        assert(hipMemset(ptr,0,w[j]->nb[2]+4096)==hipSuccess);
        assert(hipMemcpy(ptr,shuffled[j].data()+size_t(expert)*w[j]->nb[2],w[j]->nb[2],hipMemcpyHostToDevice)==hipSuccess);
        owners.push_back(ptr);host[size_t(j)*e+expert]=reinterpret_cast<uintptr_t>(ptr);
    }
    uintptr_t*device=nullptr;assert(hipMalloc((void**)&device,host.size()*8)==hipSuccess);
    assert(hipMemcpy(device,host.data(),host.size()*8,hipMemcpyHostToDevice)==hipSuccess);
    const void*bases[3]={w[0]->data,w[1]->data,w[2]->data};const void*tables[3]={device,device+e,device+2*e};
    auto stream=ggml_backend_cuda_get_stream(backend);
    assert(ggml_cuda_ds41_publish_expert_triple(bases,tables,e,0,stream));
    auto redirected=execute();
    for(int j=0;j<3;++j){size_t mismatch=0,unchanged=0;double d2=0,p2=0;
        for(size_t i=size_t(j)*rows*used*tokens;i<size_t(j+1)*rows*used*tokens;++i){mismatch+=redirected[i]!=expected[i];unchanged+=redirected[i]==baseline[i];double d=redirected[i]-expected[i];d2+=d*d;p2+=double(expected[i])*expected[i];}
        std::cerr<<"projection "<<j<<" mismatch="<<mismatch<<" unchanged="<<unchanged<<" nmse="<<d2/p2<<"\n";}
    assert(redirected==expected);assert(execute()==expected);
    auto &cuda=*static_cast<ggml_backend_cuda_context*>(backend->context);
    ggml_cuda_mul_mat_q_pair(cuda,w[0],w[1],x,ids,y[0],y[1]);
    for(int j=0;j<2;++j){std::vector<float> actual(size_t(rows)*used*tokens);ggml_backend_tensor_get(y[j],actual.data(),0,actual.size()*4);assert(std::equal(actual.begin(),actual.end(),expected.begin()+size_t(j)*actual.size()));}
    for(auto tensor:w)ggml_cuda_ds41_unregister_expert_pointers(tensor->data);
    assert(execute()==baseline); // Null lookup fallback restored, same graph.
    for(auto ptr:owners)assert(hipFree(ptr)==hipSuccess);assert(hipFree(device)==hipSuccess);
    ggml_backend_buffer_free(buffer);ggml_free(context);ggml_backend_free(backend);
    std::cout<<"PASS rows="<<rows<<" tokens="<<tokens<<" CPU_nmse="<<error/power<<" null/identity/independent shuffled tables/replay/paired distinct tables\n";
}
int main(){
    assert(!mmq_supports_independent_experts(GGML_TYPE_Q4_0,1,1,true));
    assert(!mmq_supports_independent_experts(GGML_TYPE_IQ2_XXS,2,1,true));
    assert(!mmq_supports_independent_experts(GGML_TYPE_Q2_K,1,2,true));
    assert(!mmq_supports_independent_experts(GGML_TYPE_IQ2_XXS,1,1,false));
    run(64,256);run(70,32);
}
