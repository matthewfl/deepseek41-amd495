// Model-free comparison with existing, unfused ggml projection kernels.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_compact_tier_ffn.cuh"
#include "ggml-quants.h"
#include "ggml.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define CK(call) do { auto e=(call); if(e!=hipSuccess){std::fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(e));std::abort();} }while(0)
template<class T> T *upload(const std::vector<T>&v) {
    T *p=nullptr; CK(hipMalloc(&p,v.size()*sizeof(T)));
    CK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice)); return p;
}
template<class T> T *allocate(size_t n) { T *p=nullptr;CK(hipMalloc(&p,n*sizeof(T)));return p; }
__global__ void activate_reference(const float*g,const float*u,float*h,int n,float limit) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)h[i]=ggml_cuda_op_swiglu_ds4_single(g[i],u[i],limit);
}
static void run(int dim,int inter,int routes,int input_rows,bool mixed) {
    constexpr int experts=4;
    std::mt19937 rng(5731+dim+routes);
    std::normal_distribution<float> random(0.f,.1f);
    std::vector<uint8_t> formats(experts,mixed?1:16);
    if(mixed) formats[1]=formats[3]=16;
    std::vector<uint64_t> pointers(6*experts);
    std::vector<void*> owned;
    for(int p=0;p<3;++p) for(int e=0;e<experts;++e) {
        const int rows=p==2?dim:inter,cols=p==2?inter:dim;
        const ggml_type type=formats[e]==1?GGML_TYPE_IQ1_S:p==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;
        std::vector<float>w(size_t(rows)*cols),importance(cols,1.f);
        for(auto &value:w)value=random(rng);
        std::vector<uint8_t> packed(size_t(rows)*ggml_row_size(type,cols));
        assert(ggml_quantize_chunk(type,w.data(),packed.data(),0,rows,cols,importance.data())==packed.size());
        auto *device=upload(packed);owned.push_back(device);pointers[p*experts+e]=uint64_t(device);
    }
    std::vector<float>x(size_t(input_rows)*dim),routing(routes);
    std::vector<int32_t>ids(routes);
    for(auto &value:x)value=random(rng);
    for(int r=0;r<routes;++r){ids[r]=(r*3+r/4)%experts;routing[r]=r%5==0?0.f:.25f;}
    auto*dp=upload(pointers);auto*df=upload(formats);auto*di=upload(ids);auto*dx=upload(x);auto*dr=upload(routing);
    auto *qx=allocate<block_q8_1>(size_t(input_rows)*dim/32);
    auto *qh=allocate<block_q8_1>(size_t(routes)*inter/32);
    auto *gate=allocate<float>(size_t(routes)*inter),*up=allocate<float>(size_t(routes)*inter);
    auto *hidden=allocate<float>(size_t(routes)*inter),*reference=allocate<float>(size_t(routes)*dim);
    auto *candidate=allocate<float>(size_t(routes)*dim);
    ds41_iq1::quantize_rows<<<dim3((dim+127)/128,input_rows),128>>>(dx,qx,dim,input_rows,dim);
    for(int p=0;p<2;++p) {
        auto *out=p?up:gate;
        ds41_iq1::route_gemv<1><<<dim3((inter+3)/4,routes),128>>>(dp+p*experts,df,di,qx,out,dim,inter,routes,input_rows,experts,inter);
        ds41_iq1::route_gemv<16><<<dim3((inter+3)/4,routes),128>>>(dp+p*experts,df,di,qx,out,dim,inter,routes,input_rows,experts,inter);
    }
    activate_reference<<<(routes*inter+255)/256,256>>>(gate,up,hidden,routes*inter,10.f);
    ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128>>>(hidden,qh,inter,routes,inter);
    ds41_iq1::route_gemv<1><<<dim3((dim+3)/4,routes),128>>>(dp+2*experts,df,di,qh,reference,inter,dim,routes,routes,experts,dim,dr);
    ds41_iq1::route_gemv<10,16><<<dim3((dim+3)/4,routes),128>>>(dp+2*experts,df,di,qh,reference,inter,dim,routes,routes,experts,dim,dr);
    CK(hipGetLastError());CK(hipDeviceSynchronize());
    std::vector<float> expected(size_t(routes)*dim),actual(expected.size());
    CK(hipMemcpy(expected.data(),reference,expected.size()*sizeof(float),hipMemcpyDeviceToHost));
    ds41_mixed::Workspace workspace{};workspace.q8_input=qx;workspace.q8_hidden=qh;workspace.hidden=hidden;
    CK(ds41_compact_tier::launch(dp,df,di,dx,dr,candidate,workspace,dim,inter,routes,input_rows,experts,dim,10.f,nullptr,mixed));
    CK(hipMemcpy(actual.data(),candidate,actual.size()*sizeof(float),hipMemcpyDeviceToHost));
    double error=0,energy=0;
    for(size_t i=0;i<actual.size();++i) {
        assert(std::isfinite(actual[i])&&std::isfinite(expected[i]));
        const double delta=actual[i]-expected[i];error+=delta*delta;energy+=double(expected[i])*expected[i];
    }
    const double nmse=error/std::max(energy,1e-30);assert(nmse<1e-10);
    std::printf("PASS compact tiers dim=%d inter=%d routes=%d input_rows=%d mixed=%d nmse=%.9g\n",dim,inter,routes,input_rows,mixed,nmse);
    for(void*p:owned)CK(hipFree(p));
    for(void*p:{static_cast<void*>(dp),static_cast<void*>(df),static_cast<void*>(di),static_cast<void*>(dx),static_cast<void*>(dr),static_cast<void*>(qx),static_cast<void*>(qh),static_cast<void*>(gate),static_cast<void*>(up),static_cast<void*>(hidden),static_cast<void*>(reference),static_cast<void*>(candidate)})CK(hipFree(p));
}
int main() {
    int count=0;if(hipGetDeviceCount(&count)!=hipSuccess||!count)return 77;
    ggml_quantize_init(GGML_TYPE_IQ1_S);ggml_quantize_init(GGML_TYPE_IQ2_XXS);
    for(bool mixed:{false,true})for(int routes:{1,6,18,30,72})
        run(512,256,routes,routes==6?1:routes,mixed);
    run(768,512,6,1,true);
}
