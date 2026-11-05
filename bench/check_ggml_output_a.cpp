// Actual GGML MXFP8 Q_B profile control. No model or algorithm override.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>
#include <cstdlib>
#define H(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));abort();}}while(0)
#define B(x) assert((x)==HIPBLAS_STATUS_SUCCESS)
static uint16_t bf(float f){uint32_t u;memcpy(&u,&f,4);u+=32767+((u>>16)&1);return u>>16;}
static float fp(uint16_t h){uint32_t u=uint32_t(h)<<16;float f;memcpy(&f,&u,4);return f;}
static void ptr(const char*n,void*p){hipPointerAttribute_t a{};H(hipPointerGetAttributes(&a,p));printf("POINTER %s=%p mod256=%zu mod4096=%zu memoryType=%d device=%d managed=%d\n",n,p,size_t(p)%256,size_t(p)%4096,int(a.type),a.device,a.isManaged);}
int main(int argc,char**argv){assert(argc==2&&!strcmp(argv[1],"--run"));setvbuf(stdout,nullptr,_IONBF,0);
 constexpr int K=4096,M=1024,G=8; const int N=getenv("DS41_OUTPUT_A_TOKENS")?atoi(getenv("DS41_OUTPUT_A_TOKENS")):2048;assert(N==512||N==1024||N==2048);auto backend=ggml_backend_cuda_init(0);assert(backend);
 auto c=ggml_init({ggml_tensor_overhead()*16+ggml_graph_overhead_custom(16,false),nullptr,true});assert(c);
 auto*w=ggml_new_tensor_3d(c,GGML_TYPE_MXFP8,K,M,G);auto*storage=ggml_new_tensor_3d(c,GGML_TYPE_F32,K,G,N);auto*x=ggml_permute(c,storage,0,2,1,3);auto*y=ggml_mul_mat(c,w,x);ggml_set_output(y);
 auto*g=ggml_new_graph_custom(c,16,false);ggml_build_forward_expand(g,y);
 const bool mapped=getenv("DS41_OUTPUT_A_GRAPH_MAPPED")!=nullptr;
 if(mapped){size_t free_bytes,total_bytes;H(hipMemGetInfo(&free_bytes,&total_bytes));size_t granted=ggml_backend_cuda_set_host_spill(0,free_bytes+(size_t(512)<<20),size_t(1)<<30);assert(granted>=(size_t(512)<<20));printf("MAPPED_POLICY graph_only_native_free=%zu carve_reserve=%zu host_cap=%zu\n",free_bytes,free_bytes+(size_t(512)<<20),granted);}
 auto buffer=ggml_backend_alloc_ctx_tensors(c,backend);assert(buffer);
 if(mapped){printf("MAPPED_GRAPH live_locked_bytes=%zu\n",ggml_backend_cuda_host_spill_bytes(0));assert(ggml_backend_cuda_host_spill_bytes(0)>0);ggml_backend_cuda_set_host_spill(0,0,0);}
 std::vector<block_mxfp8> encoded(size_t(K)*M*G/QK_MXFP8);std::vector<float> input(size_t(K)*N*G),row(K),output(size_t(M)*N*G);uint32_t seed=713;
 auto next=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return float(int(seed%257)-128)/128;};
 for(int r=0;r<M*G;++r){for(auto&v:row)v=next()*.02f;quantize_row_mxfp8_ref(row.data(),encoded.data()+size_t(r)*K/QK_MXFP8,K);}for(auto&v:input)v=next()*.1f;
 ggml_backend_tensor_set(w,encoded.data(),0,encoded.size()*sizeof(block_mxfp8));ggml_backend_tensor_set(storage,input.data(),0,input.size()*4);
 ptr("encoded_weight",w->data);ptr("F32_input_storage",storage->data);printf("SHAPE W[%d,%d,%d] X[%d,%d,%d] strides=%zu,%zu,%zu Y[%lld,%lld,%lld]\n",K,M,G,K,N,G,x->nb[0],x->nb[1],x->nb[2],(long long)y->ne[0],(long long)y->ne[1],(long long)y->ne[2]);assert(x->nb[1]==size_t(K)*G*4&&x->nb[2]==size_t(K)*4);ptr("F32_output",y->data);
 puts("PROFILE_FIRST actual GGML outputA eight distinct MXFP8 weights/permuted F32input; legacy pool, not admitted serving arena");
 assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);ggml_backend_tensor_get(y,output.data(),0,output.size()*4);
 // The first library GEMM above is the profile target. Reference is later.
 std::vector<uint16_t> wb(size_t(K)*M*G),xb(input.size()),reference(output.size());
 for(int r=0;r<M*G;++r){dequantize_row_mxfp8(encoded.data()+size_t(r)*K/QK_MXFP8,row.data(),K);for(int k=0;k<K;++k)wb[size_t(r)*K+k]=bf(row[k]);}for(int g=0;g<G;++g)for(int n=0;n<N;++n)for(int k=0;k<K;++k)xb[(size_t(g)*N+n)*K+k]=bf(input[(size_t(n)*G+g)*K+k]);
 void *dw,*dx,*dy;H(hipMalloc(&dw,wb.size()*2));H(hipMalloc(&dx,xb.size()*2));H(hipMalloc(&dy,reference.size()*2));H(hipMemcpy(dw,wb.data(),wb.size()*2,hipMemcpyHostToDevice));H(hipMemcpy(dx,xb.data(),xb.size()*2,hipMemcpyHostToDevice));ptr("reference_BF16_weight",dw);ptr("reference_BF16_input",dx);ptr("reference_BF16_output",dy);
 hipblasHandle_t h;B(hipblasCreate(&h));float alpha=1,beta=0;for(int g=0;g<G;++g)B(hipblasGemmEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,M,N,K,&alpha,(uint16_t*)dw+size_t(g)*M*K,HIP_R_16BF,K,(uint16_t*)dx+size_t(g)*N*K,HIP_R_16BF,K,&beta,(uint16_t*)dy+size_t(g)*N*M,HIP_R_16BF,M,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));H(hipDeviceSynchronize());H(hipMemcpy(reference.data(),dy,reference.size()*2,hipMemcpyDeviceToHost));
 size_t unequal=0;double ss=0,rr=0,maxabs=0,sample=0;for(size_t i=0;i<output.size();++i){assert(std::isfinite(output[i]));double ref=fp(reference[i]),d=output[i]-ref;unequal+=output[i]!=ref;ss+=d*d;rr+=ref*ref;maxabs=fmax(maxabs,fabs(d));}
 for(int s=0;s<64;++s){int m=(s*131+7)%M,n=(s*7919+17)%N,g=s%G;double sum=0;for(int k=0;k<K;++k){auto &b=encoded[((size_t(g)*M+m)*K+k)/QK_MXFP8];unsigned code=b.qs[k%QK_MXFP8],mag=code&127,e=mag>>3,t=mag&7;double v=std::ldexp(double(e?8+t:t),int(b.e[(k%QK_MXFP8)/32])+(e?int(e)-137:-136));sum+=(code&128?-v:v)*fp(xb[(size_t(g)*N+n)*K+k]);}sample=fmax(sample,fabs(double(output[(size_t(g)*N+n)*M+m])-fp(bf(float(sum)))));}
 printf("QUALITY elements=%zu unequal=%zu NMSE=%.12g maxabs=%.12g FP64_BF16_sample_maxabs=%.12g\n",output.size(),unequal,ss/fmax(rr,1e-30),maxabs,sample);assert(unequal==0&&sample<=.001);

 if(!getenv("DS41_OUTPUT_A_TRACE_ONLY")){
 auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));hipEvent_t begin,end;H(hipEventCreate(&begin));H(hipEventCreate(&end));
 for(int i=0;i<2;++i){assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);}
 for(int window=0;window<4;++window){ggml_backend_synchronize(backend);auto wall0=std::chrono::steady_clock::now();H(hipEventRecord(begin,stream));for(int i=0;i<3;++i)assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);H(hipEventRecord(end,stream));H(hipEventSynchronize(end));ggml_backend_synchronize(backend);auto wall1=std::chrono::steady_clock::now();float ms;H(hipEventElapsedTime(&ms,begin,end));printf("GRAPH_WINDOW %d repeats3 cpu_wall_ms=%.9g hip_event_ms=%.9g useful_GF=%.9g\n",window,std::chrono::duration<double,std::milli>(wall1-wall0).count()/3,ms/3,2.*G*M*N*K/1e9);}
 H(hipEventDestroy(begin));H(hipEventDestroy(end));
 }
 B(hipblasDestroy(h));H(hipFree(dw));H(hipFree(dx));H(hipFree(dy));ggml_backend_buffer_free(buffer);if(mapped)assert(ggml_backend_cuda_host_spill_bytes(0)==0);ggml_free(c);ggml_backend_free(backend);puts("PASS actual GGML outputA control");
}
