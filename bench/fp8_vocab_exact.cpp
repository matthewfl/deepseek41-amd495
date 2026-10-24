// Diagnostic q1/q3 FP8 bound/refine pipeline. No production dispatch or admission.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include "common/cuda_graph_overrides.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>
#define H(c) do{auto e=(c);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));abort();}}while(0)
constexpr int K=5120,V=129280;
// Matches the maintained mmvf.cu HIP BF16 q1 path: 256 threads, float2
// pairs, two ordered FMA updates and the same two XOR warp reductions.
template<int B> __global__ void refine(const uint16_t *w,const float *x,const int *ids,float *out) {
    __shared__ float partial[32];
    const int t=threadIdx.x,row=ids[blockIdx.x];float sum=0;
    if(t<32)partial[t]=0;
    const int *w2=reinterpret_cast<const int *>(w+size_t(row)*K);
    const float2 *x2=reinterpret_cast<const float2 *>(x);
#pragma unroll 8
    for(int c=t;c<K/2;c+=B){unsigned packed=w2[c];float2 y=x2[c];
        sum+=__uint_as_float((packed&65535)<<16)*y.x;
        sum+=__uint_as_float(packed&0xffff0000)*y.y;}
    for(int d=16;d;d>>=1)sum+=__shfl_xor(sum,d,32);
    partial[t/32]=sum;__syncthreads();
    if(t<32){sum=partial[t];for(int d=16;d;d>>=1)sum+=__shfl_xor(sum,d,32);}
    if(t==0)out[blockIdx.x]=sum;
}
template<class T> std::vector<T> read(const char *path){std::ifstream f(path,std::ios::binary|std::ios::ate);assert(f);size_t n=f.tellg();assert(n%sizeof(T)==0);std::vector<T> r(n/sizeof(T));f.seekg(0);f.read((char*)r.data(),n);assert(f);return r;}
struct Graph {
    ggml_context *ctx;ggml_tensor *out;ggml_cgraph *g;ggml_gallocr_t alloc;
    Graph(ggml_backend_t b,ggml_tensor *w,ggml_tensor *x){ctx=ggml_init({ggml_tensor_overhead()*8+ggml_graph_overhead_custom(8,false),nullptr,true});out=ggml_mul_mat(ctx,w,x);ggml_set_output(out);g=ggml_new_graph_custom(ctx,8,false);ggml_build_forward_expand(g,out);alloc=ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));assert(ggml_gallocr_alloc_graph(alloc,g));}
    ~Graph(){ggml_gallocr_free(alloc);ggml_free(ctx);}
};
static double now(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char **argv){assert(argc==3);int count=atoi(argv[1]),Q=atoi(argv[2]);assert(count>0&&count<=64);assert(Q==1||Q==3);
    setenv("GGML_CUDA_EAGER_REPLAY","0",1);setenv("GGML_CUDA_EAGER_POOL_ARENA","0",1);
    luce::common::ScopedCudaGraphOverrides overrides(true,0,false,GGML_CUDA_DS4_MIX_MMV_PAGED_MAX_TOKENS,true);
    const char *base="/home/llm-server/llm-lab/cache/hnsw-vocab/capture-v1/";
    auto weights=read<uint16_t>((std::string(base)+"head5120.bf16").c_str());assert(weights.size()==size_t(V)*K);
    auto queries=read<float>((std::string(base)+"head5120.queries.f32").c_str());assert(queries.size()%K==0);
    std::vector<block_mxfp8> packed(size_t(V)*K/256);std::vector<double> norm(V),cnorm(V),residual(V);
    std::vector<float> row(K),decoded(K);
    for(int r=0;r<V;++r){for(int k=0;k<K;++k){unsigned bits=unsigned(weights[size_t(r)*K+k])<<16;memcpy(&row[k],&bits,4);assert(std::isfinite(row[k])&&(row[k]==0||fabs(row[k])>=std::numeric_limits<float>::min()));}
        quantize_row_mxfp8_ref(row.data(),packed.data()+size_t(r)*K/256,K);dequantize_row_mxfp8(packed.data()+size_t(r)*K/256,decoded.data(),K);
        double a=0,b=0,c=0;for(int k=0;k<K;++k){assert(std::isfinite(decoded[k])&&(decoded[k]==0||fabs(decoded[k])>=std::numeric_limits<float>::min()));a+=double(row[k])*row[k];b+=double(decoded[k])*decoded[k];double d=double(row[k])-decoded[k];c+=d*d;}
        // Larger than the F64 positive-sum rounding error by several times.
        norm[r]=std::nextafter(sqrt(a*(1+1e-11)),INFINITY);cnorm[r]=std::nextafter(sqrt(b*(1+1e-11)),INFINITY);residual[r]=std::nextafter(sqrt(c*(1+1e-11)),INFINITY);}
    auto backend=ggml_backend_cuda_init(0);assert(backend);auto stream=(hipStream_t)ggml_backend_cuda_get_stream(backend);
    auto ctx=ggml_init({ggml_tensor_overhead()*8,nullptr,true});auto *w=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,K,V);auto *c=ggml_new_tensor_2d(ctx,GGML_TYPE_MXFP8,K,V);auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,K,Q);auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
    ggml_backend_tensor_set(w,weights.data(),0,weights.size()*2);ggml_backend_tensor_set(c,packed.data(),0,packed.size()*sizeof(block_mxfp8));
    weights.clear();weights.shrink_to_fit();packed.clear();packed.shrink_to_fit();
    int *device_ids;float *device_scores;H(hipMalloc(&device_ids,V*Q*4));H(hipMalloc(&device_scores,V*Q*4));
    std::vector<float> full(V*Q),coarse(V*Q),scores(V*Q);std::vector<int> ids;ids.reserve(V);
    const double ops=2*K+256,gamma=ops*0x1p-24/(1-ops*0x1p-24),ftz=ops*std::numeric_limits<float>::min();
    double baseline_total=0,pipeline_total=0,coarse_total=0;int fallbacks=0;size_t total_candidates=0,max_candidates=0;
    {
    Graph fullg(backend,w,x),coarseg(backend,c,x);
    for(int test=-2;test<count;++test){
        int sample=test<0?0:test*(queries.size()/K-Q)/std::max(count-1,1);
        const float *q=queries.data()+size_t(sample)*K;
        double qnorm[3]={};
        for(int j=0;j<Q;++j){double q2=0;for(int k=0;k<K;++k){float v=q[j*K+k];assert(std::isfinite(v)&&(v==0||fabs(v)>=std::numeric_limits<float>::min()));q2+=double(v)*v;}qnorm[j]=std::nextafter(sqrt(q2*(1+1e-11)),INFINITY);}
        ggml_backend_tensor_set(x,q,0,K*Q*4);
        double t=now();assert(ggml_backend_graph_compute(backend,fullg.g)==GGML_STATUS_SUCCESS);double baseline=now()-t;ggml_backend_tensor_get(fullg.out,full.data(),0,V*Q*4);
        int gold[3],best[3];float initial[3];
        for(int j=0;j<Q;++j)gold[j]=std::max_element(full.begin()+j*V,full.begin()+(j+1)*V)-full.begin()-j*V;
        t=now();double ct=now();assert(ggml_backend_graph_compute(backend,coarseg.g)==GGML_STATUS_SUCCESS);double coarse_ms=now()-ct;ggml_backend_tensor_get(coarseg.out,coarse.data(),0,V*Q*4);
        for(int j=0;j<Q;++j){best[j]=std::max_element(coarse.begin()+j*V,coarse.begin()+(j+1)*V)-coarse.begin()-j*V;
            H(hipMemcpyAsync(device_ids+j*V,&best[j],4,hipMemcpyHostToDevice,stream));
            if(Q==1)refine<256><<<1,256,0,stream>>>((uint16_t*)w->data,(float*)x->data+j*K,device_ids+j*V,device_scores+j*V);
            else refine<128><<<1,128,0,stream>>>((uint16_t*)w->data,(float*)x->data+j*K,device_ids+j*V,device_scores+j*V);
            H(hipMemcpyAsync(initial+j,device_scores+j*V,4,hipMemcpyDeviceToHost,stream));}
        H(hipStreamSynchronize(stream));
        bool fallback=false;size_t round_candidates=0;
        for(int j=0;j<Q;++j){assert(memcmp(initial+j,&full[j*V+best[j]],4)==0);
            // Do not rely on matching reductions for the pruning certificate.
            double lower=initial[j]-2*gamma*norm[best[j]]*qnorm[j]-2*ftz;
            ids.clear();for(int r=0;r<V;++r){assert(std::isfinite(coarse[j*V+r])&&std::isfinite(full[j*V+r]));assert((norm[r]+cnorm[r])*qnorm[j]<std::numeric_limits<float>::max()/4);double bound=(residual[r]+gamma*(norm[r]+cnorm[r]))*qnorm[j]+ftz;
                double upper=std::nextafter(double(coarse[j*V+r])+bound,INFINITY);if(upper>=lower)ids.push_back(r);}
            assert(!ids.empty());round_candidates+=ids.size();H(hipMemcpyAsync(device_ids+j*V,ids.data(),ids.size()*4,hipMemcpyHostToDevice,stream));
            if(Q==1)refine<256><<<ids.size(),256,0,stream>>>((uint16_t*)w->data,(float*)x->data+j*K,device_ids+j*V,device_scores+j*V);
            else refine<128><<<ids.size(),128,0,stream>>>((uint16_t*)w->data,(float*)x->data+j*K,device_ids+j*V,device_scores+j*V);
            H(hipMemcpyAsync(scores.data()+j*V,device_scores+j*V,ids.size()*4,hipMemcpyDeviceToHost,stream));H(hipStreamSynchronize(stream));
            int answer_index=0;for(size_t i=0;i<ids.size();++i){assert(memcmp(&scores[j*V+i],&full[j*V+ids[i]],4)==0);if(scores[j*V+i]>scores[j*V+answer_index])answer_index=i;}
            int answer=ids[answer_index];assert(answer==gold[j]);
            // Candidate/native reductions can each err by gamma*||w||||x||.
            // Strict dominance only; exact ties and overlapping intervals fallback.
            double winner_lower=scores[j*V+answer_index]-2*gamma*norm[answer]*qnorm[j]-2*ftz;
            for(size_t i=0;i<ids.size();++i)if(int(i)!=answer_index && scores[j*V+i]+2*gamma*norm[ids[i]]*qnorm[j]+2*ftz>=winner_lower)fallback=true;
        }
        if(fallback){assert(ggml_backend_graph_compute(backend,fullg.g)==GGML_STATUS_SUCCESS);ggml_backend_tensor_get(fullg.out,scores.data(),0,V*Q*4);for(int j=0;j<Q;++j)assert(std::max_element(scores.begin()+j*V,scores.begin()+(j+1)*V)-scores.begin()-j*V==gold[j]);}
        double pipeline=now()-t;
        if(test>=0){fallbacks+=fallback;baseline_total+=baseline;pipeline_total+=pipeline;coarse_total+=coarse_ms;total_candidates+=round_candidates;max_candidates=std::max(max_candidates,round_candidates);printf("{\"sample\":%d,\"q\":%d,\"candidates\":%zu,\"fallback\":%s,\"baseline_ms\":%.6f,\"coarse_ms\":%.6f,\"pipeline_ms\":%.6f,\"candidate_scores_bitexact\":true}\n",sample,Q,round_candidates,fallback?"true":"false",baseline,coarse_ms,pipeline);fflush(stdout);}
    }}
    printf("{\"q\":%d,\"fallbacks\":%d,\"queries\":%d,\"baseline_mean_ms\":%.6f,\"coarse_mean_ms\":%.6f,\"pipeline_mean_ms\":%.6f,\"mean_candidates\":%.3f,\"max_candidates\":%zu}\n",Q,fallbacks,count,baseline_total/count,coarse_total/count,pipeline_total/count,double(total_candidates)/count,max_candidates);
    H(hipFree(device_ids));H(hipFree(device_scores));ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
}
