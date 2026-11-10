// Actual GGML MXFP8 Q_B profile control. No model or algorithm override.
#include "qb_workspace_control.h"
#include "nlohmann/json.hpp"
#include <unistd.h>
#include <iostream>
using Json=nlohmann::json;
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
int main(int argc,char**argv){assert(argc==2&&!strcmp(argv[1],"--run"));
 assert(getuid()==1001&&geteuid()==1001);
 FILE*protocol=fdopen(dup(STDOUT_FILENO),"w");assert(protocol);setvbuf(protocol,nullptr,_IONBF,0);assert(dup2(STDERR_FILENO,STDOUT_FILENO)>=0);setvbuf(stdout,nullptr,_IONBF,0);
 auto emit=[&](const Json&j){auto line=j.dump();assert(fprintf(protocol,"%s\n",line.c_str())>0);};
 auto receive=[&](const char*type,const std::string&phase){std::string line;assert(std::getline(std::cin,line));auto j=Json::parse(line);assert(j.at("type")==type&&j.at("phase")==phase);};
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);
 luce::common::configure_private_hip_wait_policy(true,false,0);
 const char*backing_env=getenv("DS41_QB_MAPPED");const bool mapped=backing_env&&!strcmp(backing_env,"1");
 auto metadata=luce::common::PinnedOwnerPool::create();auto bank=QBBank::create_pinned(metadata,size_t(1)<<30);

#if defined(DS41_DENSE_OUTPUT_B)
 constexpr int K=8192,M=5120,N=2048;const char*role="output_b";
#else
 constexpr int K=1280,M=32768,N=2048;const char*role="query_b";
#endif
auto backend=ggml_backend_cuda_init(0);assert(backend);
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
 auto pool=std::make_unique<QBFixedPool>(bank,mapped,541216768);auto*arena=pool.get();assert(arena->capacity>4096);arena->capacity-=4096;H(hipMemset(static_cast<char*>(arena->base)+arena->capacity,0x5a,4096));ctx.pools[0][0]=std::move(pool);
 ptr("controlled_pool_arena",arena->base);printf("OWNER mode=%s graphbytes=%zu poolbytes=%zu nativefirstOOM_not_used1 physicalbankcap1GiB1 real_sameVA_mlock_for_mapped1\n",mapped?"mapped":"native",graphbytes,arena->capacity);
 std::vector<block_mxfp8> encoded(size_t(K)*M/QK_MXFP8);std::vector<float> input(size_t(K)*N),row(K),output(size_t(M)*N);uint32_t seed=713;
 auto next=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return float(int(seed%257)-128)/128;};
 for(int r=0;r<M;++r){for(auto&v:row)v=next()*.02f;quantize_row_mxfp8_ref(row.data(),encoded.data()+size_t(r)*K/QK_MXFP8,K);}for(auto&v:input)v=next()*.1f;
 ggml_backend_tensor_set(w,encoded.data(),0,encoded.size()*sizeof(block_mxfp8));ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
 ptr("encoded_weight",w->data);ptr("F32_input",x->data);ptr("F32_output",y->data);
 printf("PROFILE_FIRST actual GGML %s default BF16/F32acc/BF16 %dx%dx%d physical_pool=541216768 guard_bytes=4096\n",role,M,N,K);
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
 auto check_guard=[&]{unsigned char bytes[4096];H(hipMemcpy(bytes,static_cast<char*>(arena->base)+arena->capacity,4096,hipMemcpyDeviceToHost));for(auto b:bytes)assert(b==0x5a);};
 auto check_inputs=[&]{std::vector<block_mxfp8> ew(encoded.size());std::vector<float> fx(input.size());std::vector<uint16_t> ww(wb.size()),xx(xb.size());ggml_backend_tensor_get(w,ew.data(),0,ew.size()*sizeof(block_mxfp8));ggml_backend_tensor_get(x,fx.data(),0,fx.size()*4);H(hipMemcpy(ww.data(),pw.ptr,ww.size()*2,hipMemcpyDeviceToHost));H(hipMemcpy(xx.data(),px.ptr,xx.size()*2,hipMemcpyDeviceToHost));assert(!memcmp(ew.data(),encoded.data(),ew.size()*sizeof(block_mxfp8))&&!memcmp(fx.data(),input.data(),fx.size()*4)&&ww==wb&&xx==xb);};
 auto check_graph=[&]{ggml_backend_tensor_get(y,output.data(),0,output.size()*4);for(size_t i=0;i<output.size();++i)assert(std::isfinite(output[i])&&output[i]==fp(reference[i]));};
 auto check_isolated=[&]{std::vector<uint16_t> words(reference.size());H(hipMemcpy(words.data(),py.ptr,words.size()*2,hipMemcpyDeviceToHost));assert(words==reference);};
 check_guard();check_inputs();check_graph();check_isolated();
 for(int phase=0;phase<2;++phase){
  auto fn=[&]{if(phase)gemm();else graph();};for(int j=0;j<3;++j)fn();H(hipStreamSynchronize(stream));
  H(hipEventRecord(begin,stream));fn();H(hipEventRecord(end,stream));H(hipEventSynchronize(end));float estimate=0;H(hipEventElapsedTime(&estimate,begin,end));assert(estimate>0&&std::isfinite(estimate));
  int repeats=std::max(1,std::min(4096,int(std::ceil(1100./estimate))));
  std::string id=std::string(role)+"_"+(mapped?"mapped":"native")+"_"+(phase?"gemm":"graph");
  emit({{"type","READY"},{"phase",id}});receive("GO",id);
  auto wall_start=std::chrono::steady_clock::now();H(hipEventRecord(begin,stream));for(int j=0;j<repeats;++j)fn();H(hipEventRecord(end,stream));H(hipEventSynchronize(end));float elapsed=0;H(hipEventElapsedTime(&elapsed,begin,end));
  auto wall_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-wall_start).count();
  emit({{"type","DONE"},{"phase",id},{"gpu_ms",elapsed},{"logical_read_bytes",nullptr},{"logical_write_bytes",nullptr},{"repeats",repeats},{"childwall_ns",wall_ns},{"role",role},{"M",M},{"N",N},{"K",K},{"useful_dot_flops_per_repeat",uint64_t(2)*M*N*K},{"backing",mapped?"locked_mapped":"native"},{"scope",phase?"isolated actual converted pool spans":"actual GGML conversions + GEMM + promotion"}});receive("ACK",id);
  check_graph();check_isolated();check_inputs();check_guard();
 }
 // Verify isolated GEMM did not change the exact BF16 result boundary.
 std::vector<uint16_t> isolated(reference.size());H(hipMemcpy(isolated.data(),py.ptr,isolated.size()*2,hipMemcpyDeviceToHost));assert(isolated==reference);H(hipEventDestroy(begin));H(hipEventDestroy(end));
 B(hipblasDestroy(h));H(hipFree(dw));H(hipFree(dx));H(hipFree(dy));ggml_backend_buffer_free(buffer);bank->retire_after_physical_free(std::move(graph_ticket),false);ggml_free(c);ggml_backend_free(backend);assert(bank->snapshot().physical==0);emit({{"type","PASS"},{"role",role},{"full_output_words",output.size()},{"FP64_spots",64},{"pool_guard_bytes",4096},{"physical_bank_refunded",true},{"inputs_immutable",true}});fclose(protocol);
}
