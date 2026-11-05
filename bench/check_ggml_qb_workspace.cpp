// Actual GGML MXFP8 Q_B profile control. No model or algorithm override.
#include "qb_workspace_control.h"
#include "common/hip_wait_policy.h"
#include <fstream>
#include <string>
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
#define H(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));abort();}}while(0)
#define B(x) assert((x)==HIPBLAS_STATUS_SUCCESS)
static uint16_t bf(float f){uint32_t u;memcpy(&u,&f,4);u+=32767+((u>>16)&1);return u>>16;}
static float fp(uint16_t h){uint32_t u=uint32_t(h)<<16;float f;memcpy(&f,&u,4);return f;}
static void ptr(const char*n,void*p){hipPointerAttribute_t a{};H(hipPointerGetAttributes(&a,p));printf("POINTER %s=%p mod256=%zu mod4096=%zu memoryType=%d device=%d managed=%d\n",n,p,size_t(p)%256,size_t(p)%4096,int(a.type),a.device,a.isManaged);}
int main(int argc,char**argv){assert(argc==2&&!strcmp(argv[1],"--run"));setvbuf(stdout,nullptr,_IONBF,0);
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);
 luce::common::configure_private_hip_wait_policy(true,false,0);
 const bool mapped=getenv("DS41_QB_MAPPED")!=nullptr;
 auto metadata=luce::common::PinnedOwnerPool::create();auto bank=QBBank::create_pinned(metadata,size_t(1)<<30);
 constexpr int K=1280,M=32768,N=2048;auto backend=ggml_backend_cuda_init(0);assert(backend);
 {std::ifstream maps("/proc/self/maps");std::string line;while(std::getline(maps,line))if(line.find("libamdhip")!=std::string::npos||line.find("libhsa-runtime")!=std::string::npos||line.find("librocblas")!=std::string::npos||line.find("libggml")!=std::string::npos||line.find("rocprofiler")!=std::string::npos)printf("ACTUAL_MAP %s\n",line.c_str());}
 auto c=ggml_init({ggml_tensor_overhead()*8+ggml_graph_overhead_custom(8,false),nullptr,true});assert(c);
 auto*w=ggml_new_tensor_2d(c,GGML_TYPE_MXFP8,K,M);auto*x=ggml_new_tensor_2d(c,GGML_TYPE_F32,K,N);auto*y=ggml_mul_mat(c,w,x);ggml_set_output(y);
 auto*g=ggml_new_graph_custom(c,8,false);ggml_build_forward_expand(g,y);
 const size_t graphbytes=ggml_backend_alloc_ctx_tensors_from_buft_size(c,ggml_backend_get_default_buffer_type(backend));
 auto graph_ticket=bank->try_acquire((graphbytes+4095)&~size_t(4095),QBBank::Domain::Foreground);assert(graph_ticket);
 if(mapped){size_t free,total;H(hipMemGetInfo(&free,&total));assert(ggml_backend_cuda_set_host_spill(0,free+(size_t(512)<<20),graphbytes+(size_t(1)<<20))>=graphbytes);}
 auto buffer=ggml_backend_alloc_ctx_tensors(c,backend);assert(buffer);graph_ticket.mark_materialized();
 if(mapped){assert(ggml_backend_cuda_host_spill_bytes(0)>=graphbytes);ggml_backend_cuda_set_host_spill(0,0,0);}
 auto&ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);assert(!ctx.pools[0][0]);
 auto pool=std::make_unique<QBFixedPool>(bank,mapped,541216768);auto*arena=pool.get();ctx.pools[0][0]=std::move(pool);
 ptr("controlled_pool_arena",arena->base);printf("OWNER mode=%s graphbytes=%zu poolbytes=%zu nativefirstOOM_not_used1 physicalbankcap1GiB1 real_sameVA_mlock_for_mapped1\n",mapped?"mapped":"native",graphbytes,arena->capacity);
 std::vector<block_mxfp8> encoded(size_t(K)*M/QK_MXFP8);std::vector<float> input(size_t(K)*N),row(K),output(size_t(M)*N);uint32_t seed=713;
 auto next=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return float(int(seed%257)-128)/128;};
 for(int r=0;r<M;++r){for(auto&v:row)v=next()*.02f;quantize_row_mxfp8_ref(row.data(),encoded.data()+size_t(r)*K/QK_MXFP8,K);}for(auto&v:input)v=next()*.1f;
 ggml_backend_tensor_set(w,encoded.data(),0,encoded.size()*sizeof(block_mxfp8));ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
 ptr("encoded_weight",w->data);ptr("F32_input",x->data);ptr("F32_output",y->data);
 puts("PROFILE_FIRST actual GGML Q_B default precision TN32768x2048x1280; controlled fixed real native/mapped pool; production-sized541216768B owner; benchmark only");
 auto first_stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));hipEvent_t first_begin,first_end;H(hipEventCreate(&first_begin));H(hipEventCreate(&first_end));auto first_wall=std::chrono::steady_clock::now();H(hipEventRecord(first_begin,first_stream));
 assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);ggml_backend_synchronize(backend);H(hipEventRecord(first_end,first_stream));H(hipEventSynchronize(first_end));float first_ms;H(hipEventElapsedTime(&first_ms,first_begin,first_end));printf("FIRST_GRAPH mode=%s wall_ms=%.9g event_ms=%.9g\n",mapped?"mapped":"native",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-first_wall).count(),first_ms);H(hipEventDestroy(first_begin));H(hipEventDestroy(first_end));ggml_backend_tensor_get(y,output.data(),0,output.size()*4);
 // The first library GEMM above is the profile target. Reference is later.
 std::vector<uint16_t> wb(size_t(K)*M),xb(input.size()),reference(output.size());
 for(int r=0;r<M;++r){dequantize_row_mxfp8(encoded.data()+size_t(r)*K/QK_MXFP8,row.data(),K);for(int k=0;k<K;++k)wb[size_t(r)*K+k]=bf(row[k]);}for(size_t i=0;i<input.size();++i)xb[i]=bf(input[i]);
 void *dw,*dx,*dy;H(hipMalloc(&dw,wb.size()*2));H(hipMalloc(&dx,xb.size()*2));H(hipMalloc(&dy,reference.size()*2));H(hipMemcpy(dw,wb.data(),wb.size()*2,hipMemcpyHostToDevice));H(hipMemcpy(dx,xb.data(),xb.size()*2,hipMemcpyHostToDevice));ptr("reference_BF16_weight",dw);ptr("reference_BF16_input",dx);ptr("reference_BF16_output",dy);
 hipblasHandle_t h;B(hipblasCreate(&h));float alpha=1,beta=0;B(hipblasGemmEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,M,N,K,&alpha,dw,HIP_R_16BF,K,dx,HIP_R_16BF,K,&beta,dy,HIP_R_16BF,M,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));H(hipDeviceSynchronize());H(hipMemcpy(reference.data(),dy,reference.size()*2,hipMemcpyDeviceToHost));
 size_t unequal=0;double ss=0,rr=0,maxabs=0,sample=0;for(size_t i=0;i<output.size();++i){assert(std::isfinite(output[i]));double ref=fp(reference[i]),d=output[i]-ref;unequal+=output[i]!=ref;ss+=d*d;rr+=ref*ref;maxabs=fmax(maxabs,fabs(d));}
 for(int s=0;s<64;++s){int m=(s*131+7)%M,n=(s*7919+17)%N;double sum=0;for(int k=0;k<K;++k){auto &b=encoded[(size_t(m)*K+k)/QK_MXFP8];unsigned code=b.qs[k%QK_MXFP8],mag=code&127,e=mag>>3,t=mag&7;double v=std::ldexp(double(e?8+t:t),int(b.e[(k%QK_MXFP8)/32])+(e?int(e)-137:-136));sum+=(code&128?-v:v)*fp(xb[size_t(n)*K+k]);}sample=fmax(sample,fabs(double(output[size_t(n)*M+m])-fp(bf(float(sum)))));}
 printf("QUALITY elements=%zu unequal=%zu NMSE=%.12g maxabs=%.12g FP64_BF16_sample_maxabs=%.12g\n",output.size(),unequal,ss/fmax(rr,1e-30),maxabs,sample);assert(unequal==0&&sample<=.001);
 assert(arena->recorded>=3);auto pw=arena->first[0],px=arena->first[1],py=arena->first[2];
 assert(pw.bytes==size_t(K)*M*2&&px.bytes==size_t(K)*N*2&&py.bytes==size_t(M)*N*2);
 ptr("actual_converted_BF16_weight",pw.ptr);ptr("actual_converted_BF16_input",px.ptr);ptr("actual_BF16_GEMM_output",py.ptr);
 auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));B(hipblasSetStream(h,stream));hipEvent_t begin,end;H(hipEventCreate(&begin));H(hipEventCreate(&end));
 auto graph=[&]{assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);};
 auto gemm=[&]{B(hipblasGemmEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,M,N,K,&alpha,pw.ptr,HIP_R_16BF,K,px.ptr,HIP_R_16BF,K,&beta,py.ptr,HIP_R_16BF,M,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
 for(int phase=0;phase<2;phase++){for(int warm=0;warm<2;warm++){if(phase)gemm();else graph();}H(hipDeviceSynchronize());
 for(int window=0;window<4;window++){H(hipDeviceSynchronize());auto t0=std::chrono::steady_clock::now();H(hipEventRecord(begin,stream));for(int j=0;j<5;j++){if(phase)gemm();else graph();}H(hipEventRecord(end,stream));H(hipEventSynchronize(end));auto t1=std::chrono::steady_clock::now();float ms;H(hipEventElapsedTime(&ms,begin,end));printf("TIMING mode=%s phase=%s window=%d wall_ms=%.9g event_ms=%.9g GF=171.79869184\n",mapped?"mapped":"native",phase?"isolated_same_pool_GEMM":"actual_GGML_conversions_GEMM_promotion",window,std::chrono::duration<double,std::milli>(t1-t0).count()/5,ms/5);}}
 // Verify isolated GEMM did not change the exact BF16 result boundary.
 std::vector<uint16_t> isolated(reference.size());H(hipMemcpy(isolated.data(),py.ptr,isolated.size()*2,hipMemcpyDeviceToHost));assert(isolated==reference);H(hipEventDestroy(begin));H(hipEventDestroy(end));
 B(hipblasDestroy(h));H(hipFree(dw));H(hipFree(dx));H(hipFree(dy));ggml_backend_buffer_free(buffer);bank->retire_after_physical_free(std::move(graph_ticket),false);ggml_free(c);ggml_backend_free(backend);assert(bank->snapshot().physical==0);puts("PASS actual GGML Q_B control");
}
