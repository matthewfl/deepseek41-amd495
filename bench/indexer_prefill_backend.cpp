// Host-only integrated GGML smoke: no scorer TU/kernel instantiated here.
#include "ggml.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(){
 setbuf(stdout,nullptr);setenv("LUCE_HIP_NO_AUTO_UMA","1",1);unsetenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
 unsetenv("GGML_DS4_INDEXER_M32_CACHE_B");unsetenv("GGML_DS4_INDEXER_M32");unsetenv("GGML_DS4_INDEXER_M32_PREFILL");unsetenv("GGML_DS4_INDEXER_M32_DIRECT_B");
 constexpr int T=2048,N=65536,H=32,D=128,START=129024,RATIO=2;
 auto backend=ggml_backend_cuda_init(0);assert(backend);ggml_backend_cuda_set_graphs_disabled_override(true);
 auto ctx=ggml_init({1024*1024,nullptr,true});assert(ctx);auto*q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,D,H,T);auto*w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,H,T);auto*k=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,D,N);auto*out=ggml_ds4_indexer_score(ctx,q,w,k,START,RATIO);auto*g=ggml_new_graph_custom(ctx,16,false);ggml_build_forward_expand(g,out);assert(ggml_backend_supports_op(backend,out));auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
 std::vector<float>hq(size_t(T)*H*D),hw(size_t(T)*H);std::vector<ggml_fp16_t>hk(size_t(N)*D);auto value=[](size_t i,int seed){uint32_t x=uint32_t(i)*747796405u+uint32_t(seed)*2891336453u;x=((x>>((x>>28)+4))^x)*277803737u;x^=x>>22;return float(int(x%61)-30)/64.f;};for(size_t i=0;i<hq.size();i++)hq[i]=value(i,7);for(size_t i=0;i<hk.size();i++)hk[i]=ggml_fp32_to_fp16(value(i,11));for(size_t i=0;i<hw.size();i++)hw[i]=float(i%7+1)/16.f;
 ggml_backend_tensor_set(q,hq.data(),0,hq.size()*4);ggml_backend_tensor_set(w,hw.data(),0,hw.size()*4);ggml_backend_tensor_set(k,hk.data(),0,hk.size()*2);
 printf("INTEGRATED_PHASE default_unset begin expect_true_true_false\n");assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);std::vector<float>actual(size_t(T)*N);ggml_backend_tensor_get(out,actual.data(),0,actual.size()*4);
 printf("INTEGRATED_PHASE explicit_zero begin expect_true_false_false\n");setenv("GGML_DS4_INDEXER_M32_CACHE_B","0",1);assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);std::vector<float>reference(actual.size());ggml_backend_tensor_get(out,reference.data(),0,reference.size()*4);assert(!memcmp(actual.data(),reference.data(),actual.size()*4));
 for(int t=0;t<T;t++)for(int c=0;c<N;c++){float v=actual[size_t(t)*N+c];assert(std::isfinite(v));if(c>=(START+t+1)/RATIO)assert(v==-1.e30f);else assert(v>=0);}
 double maxabs=0,error=0,power=0;for(int z=1;z<=64;z++){int t=z*31%T,c=z*2017%((START+t+1)/RATIO);double sum=0;for(int h=0;h<H;h++){double dot=0;for(int d=0;d<D;d++)dot+=double(hq[(size_t(t)*H+h)*D+d])*ggml_fp16_to_fp32(hk[size_t(c)*D+d]);sum+=fmax(dot,0.)*hw[size_t(t)*H+h];}double e=actual[size_t(t)*N+c]-sum;maxabs=fmax(maxabs,fabs(e));error+=e*e;power+=sum*sum;}assert(maxabs<1.e-5&&error/fmax(power,1.e-30)<1.e-10);
 printf("INTEGRATED_PASS actual_GGMLgraph1 default_vs_explicit0_bitexact_words%zu fullfinite_mask1 FP64spots64 maxabs%.9g nmse%.9g variant_trace_required1\n",actual.size(),maxabs,error/fmax(power,1.e-30));unsetenv("GGML_DS4_INDEXER_M32_CACHE_B");ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);return 0;
}
