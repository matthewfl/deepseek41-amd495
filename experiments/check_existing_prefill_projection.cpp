// Reuses existing reference-checked lab projection fixture; bounded 3/11 repeats.
// Synthetic routed MoE projection, repeated quantized matrix per expert. Not model TPS.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "rocmfpx.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char **argv) {
 if(argc!=7) {fprintf(stderr,"usage: probe iq2|q2|q4|q8|fp2 K M N E input_groups\n");return 2;}
 if(std::string(argv[1])!="fp2"&&std::string(argv[1])!="iq2"&&std::string(argv[1])!="q2"&&std::string(argv[1])!="q4"&&std::string(argv[1])!="q8")return 2;
 ggml_type type=std::string(argv[1])=="fp2"?GGML_TYPE_Q2_0_ROCMFP2:std::string(argv[1])=="iq2"?GGML_TYPE_IQ2_XXS:std::string(argv[1])=="q2"?GGML_TYPE_Q2_K:std::string(argv[1])=="q4"?GGML_TYPE_Q4_K:GGML_TYPE_Q8_0;
 int k=atoi(argv[2]),m=atoi(argv[3]),n=atoi(argv[4]),experts=atoi(argv[5]),groups=atoi(argv[6]);
 if(experts<6||experts>384||(groups!=1&&groups!=6))return 2;
 if(k<=0||k>16384||m<=0||m>16384||n<=0||n>16384||k%256)return 2;
 std::mt19937 rng(42);std::normal_distribution<float>d(0,.02f);
 std::vector<float>w(size_t(k)*m),x(size_t(k)*n*groups),importance(k,1.f);
 for(auto&v:w)v=d(rng);for(auto&v:x)v=d(rng);
 std::vector<unsigned char>packed(ggml_row_size(type,k)*m);
 auto bytes=type==GGML_TYPE_Q2_0_ROCMFP2
  ? rocmfpx_quantize_fp2(w.data(),packed.data(),m,k,importance.data())
  : ggml_quantize_chunk(type,w.data(),packed.data(),0,m,k,importance.data());
 if(bytes!=packed.size())return 3;
 auto backend=ggml_backend_cuda_init(0);if(!backend)return 4;
 // Synthetic-only access to the existing packed-weight WMMA path. This
 // does not enable the broad Qwen profile on the production DS4 server.
 if(std::getenv("DS41_PROBE_MMB"))ggml_backend_cuda_set_qwen4exp_profile(GGML_CUDA_QWEN4EXP_DEFAULT);
 auto ctx=ggml_init({16*1024*1024,nullptr,true});
 auto weights=ggml_new_tensor_3d(ctx,type,k,m,experts);
 // Match model placement: only constant weights may spill; graph inputs and
 // outputs stay native. Previously one context allocation spilled all three.
 const bool host_spill=std::getenv("DS41_PROBE_HOST_SPILL")!=nullptr;
 if(host_spill){size_t free_bytes=0,total_bytes=0;ggml_backend_cuda_get_device_memory(0,&free_bytes,&total_bytes);
  if(!ggml_backend_cuda_set_host_spill(0,total_bytes+1,4ull<<30))return 7;}
 auto weight_buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
 const size_t mapped_weight_bytes=ggml_backend_cuda_host_spill_bytes(0);
 if(host_spill)ggml_backend_cuda_set_host_spill(0,0,0);
 if(!weight_buffer || (host_spill && mapped_weight_bytes<ggml_nbytes(weights)))return 7;
 ggml_backend_buffer_set_usage(weight_buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
 auto input=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,groups,n);
 auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,6,n);
 std::vector<int32_t> routing(6*n);
 for(int t=0;t<n;t++)for(int j=0;j<6;j++)routing[6*t+j]=(t*17+j*53)%experts;
 auto output=ggml_mul_mat_id(ctx,weights,input,ids);auto graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,output);
 auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
 if(ggml_backend_cuda_host_spill_bytes(0)!=mapped_weight_bytes)return 7;
 if(!buffer)return 5;
 const bool distinct=std::getenv("DS41_PROBE_DISTINCT_EXPERTS")!=nullptr;
 std::vector<unsigned char>rotated(packed.size());
 for(int e=0;e<experts;e++){
  const int shift=distinct?e%m:0;
  const size_t offset=size_t(shift)*ggml_row_size(type,k);
  std::copy(packed.begin()+offset,packed.end(),rotated.begin());
  std::copy(packed.begin(),packed.begin()+offset,rotated.end()-offset);
  ggml_backend_tensor_set(weights,rotated.data(),size_t(e)*packed.size(),packed.size());
 }
 const bool registered=std::getenv("DS41_PROBE_REGISTER_POINTERS")!=nullptr;
 if(registered&&!ggml_cuda_ds41_register_expert_pointers(weights->data,weights->nb[2],experts))return 8;
 ggml_backend_tensor_set(ids,routing.data(),0,routing.size()*sizeof(int32_t));ggml_backend_tensor_set(input,x.data(),0,x.size()*4);
 auto run=[&](){if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)std::exit(6);ggml_backend_synchronize(backend);};
 for(int i=0;i<3;i++)run();
 std::vector<double>times;
 for(int i=0;i<11;i++){auto start=Clock::now();run();times.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());}
 std::sort(times.begin(),times.end());std::vector<float>got(size_t(m)*n*6);ggml_backend_tensor_get(output,got.data(),0,got.size()*4);
 std::vector<float>row(k);double se=0,ss=0,maxabs=0;bool finite=true;
 for(int r=0;r<m;r+=std::max(1,m/8)){
  for(int col=0;col<n;col+=std::max(1,n/8)){for(int group=0;group<6;group++){
   const int source_row=(r+(distinct?routing[6*col+group]%m:0))%m;
   ggml_get_type_traits(type)->to_float(packed.data()+source_row*ggml_row_size(type,k),row.data(),k);
   double expected=0;for(int j=0;j<k;j++)expected+=double(row[j])*x[(size_t(col)*groups+group%groups)*k+j];
   double actual=got[(size_t(col)*6+group)*m+r],e=actual-expected;finite&=std::isfinite(actual);se+=e*e;ss+=expected*expected;maxabs=std::max(maxabs,std::abs(e));
  }}
 }
 double nmse=se/std::max(ss,1e-30);bool pass=finite&&nmse<5e-4;
 uint64_t output_hash=14695981039346656037ull;
 for(float value:got){uint32_t bits;std::memcpy(&bits,&value,sizeof(bits));output_hash^=bits;output_hash*=1099511628211ull;pass=pass&&std::isfinite(value);}
 printf("{\"experts\":%d,\"input_groups\":%d,\"type\":\"%s\",\"k\":%d,\"m\":%d,\"n\":%d,\"weight_bytes\":%zu,\"mapped_weight_bytes\":%zu,\"warmups\":3,\"samples\":11,\"median_ms\":%.6f,\"min_ms\":%.6f,\"max_ms\":%.6f,\"sampled_rows_nmse\":%.9g,\"max_abs\":%.9g,\"output_fnv64\":\"%016llx\",\"pass\":%s}\n",experts,groups,argv[1],k,m,n,bytes*experts,mapped_weight_bytes,times[5],times.front(),times.back(),nmse,maxabs,(unsigned long long)output_hash,pass?"true":"false");
 if(registered)ggml_cuda_ds41_unregister_expert_pointers(weights->data);
 ggml_backend_buffer_free(buffer);ggml_backend_buffer_free(weight_buffer);ggml_free(ctx);ggml_backend_free(backend);ggml_quantize_free();return pass?0:1;
}
