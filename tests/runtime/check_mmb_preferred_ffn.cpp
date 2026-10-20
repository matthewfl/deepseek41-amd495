#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <vector>
#include <array>
#include <cassert>
int main(){
 const int K=5120,H=2304,N=getenv("DS41_PROBE_N")?atoi(getenv("DS41_PROBE_N")):8192,E=384,R=6;
 const bool preferred=getenv("DS41_PROBE_POINTERS");
 std::array<std::vector<unsigned char>,3> original,alternate;int projection=0;
 std::mt19937 rng(42);std::normal_distribution<float>d(0,.02f);
 auto backend=ggml_backend_cuda_init(0);if(!backend)return 2;
 if(getenv("DS41_PROBE_MMB"))ggml_backend_cuda_set_qwen4exp_profile(GGML_CUDA_QWEN4EXP_DEFAULT);
 auto ctx=ggml_init({16*1024*1024,nullptr,true});
 auto gate=ggml_new_tensor_3d(ctx,GGML_TYPE_IQ2_XXS,K,H,E);
 auto up=ggml_new_tensor_3d(ctx,GGML_TYPE_IQ2_XXS,K,H,E);
 auto down=ggml_new_tensor_3d(ctx,GGML_TYPE_Q2_K,H,K,E);
 auto wb=ggml_backend_alloc_ctx_tensors(ctx,backend);if(!wb)return 3;
 ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
 for(auto * t:{gate,up,down}){
  int k=t->ne[0],m=t->ne[1];std::vector<float>w(size_t(k)*m),im(k,1);for(auto &v:w)v=d(rng);
  std::vector<unsigned char>packed(ggml_row_size(t->type,k)*m),rotated(packed.size());
  if(ggml_quantize_chunk(t->type,w.data(),packed.data(),0,m,k,im.data())!=packed.size())return 4;
  for(int e=0;e<E;e++){size_t off=size_t(e%m)*ggml_row_size(t->type,k);std::copy(packed.begin()+off,packed.end(),rotated.begin());std::copy(packed.begin(),packed.begin()+off,rotated.end()-off);ggml_backend_tensor_set(t,rotated.data(),size_t(e)*packed.size(),packed.size());if(e==76)original[projection]=rotated;if(e==(projection==0?11:projection==1?17:23))alternate[projection]=rotated;}
  ++projection;
 }
 auto extra=ggml_init({4*1024*1024,nullptr,true});
 std::array<ggml_tensor*,3> independently_owned{},planes{};
 std::array<const void*,3> bases{gate->data,up->data,down->data},device_planes{};
 std::array<std::vector<const void*>,3> pointers;
 auto weights3=std::array<ggml_tensor*,3>{gate,up,down};
 for(int p=0;p<3;++p){auto*t=weights3[p];independently_owned[p]=ggml_new_tensor_2d(extra,t->type,t->ne[0],t->ne[1]);planes[p]=ggml_new_tensor_1d(extra,GGML_TYPE_I64,E);}
 auto extra_buffer=ggml_backend_alloc_ctx_tensors(extra,backend);if(!extra_buffer)return 9;
 for(int p=0;p<3;++p){ggml_backend_tensor_set(independently_owned[p],alternate[p].data(),0,alternate[p].size());
  pointers[p].resize(E);for(int e=0;e<E;++e)pointers[p][e]=static_cast<const unsigned char*>(weights3[p]->data)+size_t(e)*weights3[p]->nb[2];
  ggml_backend_tensor_set(planes[p],pointers[p].data(),0,E*sizeof(void*));device_planes[p]=planes[p]->data;
  if(preferred)assert(ggml_cuda_ds41_register_expert_pointers(bases[p],weights3[p]->nb[2],E));}
 uint64_t epoch=0;auto publish=[&]{for(int p=0;p<3;++p)ggml_backend_tensor_set(planes[p],pointers[p].data(),0,E*sizeof(void*));
  assert(ggml_cuda_ds41_publish_expert_triple(bases.data(),device_planes.data(),E,epoch++,ggml_backend_cuda_get_stream(backend)));};
 if(preferred)publish();
 auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,K,1,N);auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,R,N);
 auto rw=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,R,N);auto shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,K,N);
 auto a=ggml_mul_mat_id(ctx,gate,x,ids),b=ggml_mul_mat_id(ctx,up,x,ids);
 float limit=getenv("DS41_PROBE_LIMIT")?atof(getenv("DS41_PROBE_LIMIT")):10.f;
 auto mid=ggml_swiglu_ds4_split(ctx,a,b,limit);
 const bool expose=getenv("DS41_PROBE_HIDDEN");if(expose)ggml_set_output(mid);
 auto out=ggml_mul_mat_id(ctx,down,mid,ids);
 out=ggml_ds4_moe_fused_combine_shared(ctx,out,rw,shared);
 auto graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,out);
 auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);if(!buffer)return 5;
 std::vector<float> xv(size_t(K)*N),weights(size_t(R)*N),zero(size_t(K)*N,0);for(auto &v:xv)v=d(rng)*(getenv("DS41_PROBE_INPUT_SCALE")?atof(getenv("DS41_PROBE_INPUT_SCALE")):1.0);
 std::vector<int32_t>routes(size_t(R)*N);std::mt19937 rr(731);std::uniform_real_distribution<float>u(0,1);
 bool skew=getenv("DS41_PROBE_SEEDED_SKEW");
 for(int t=0;t<N;t++)for(int j=0;j<R;j++){int e=(t*17+j*53)%E;if(skew){do{e=u(rr)<.65f?int(rr()%32):int(rr()%E);}while(std::find(routes.begin()+R*t,routes.begin()+R*t+j,e)!=routes.begin()+R*t+j);}routes[R*t+j]=e;weights[R*t+j]=float(j+1)/21.f;}
 ggml_backend_tensor_set(x,xv.data(),0,xv.size()*4);ggml_backend_tensor_set(ids,routes.data(),0,routes.size()*4);ggml_backend_tensor_set(rw,weights.data(),0,weights.size()*4);ggml_backend_tensor_set(shared,zero.data(),0,zero.size()*4);
 auto run=[&](){if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)std::exit(6);ggml_backend_synchronize(backend);};
 std::vector<float> reference(size_t(K)*N),expected(reference.size()),result(reference.size());
 if(preferred){
  run();ggml_backend_tensor_get(out,reference.data(),0,reference.size()*4);
  for(int p=0;p<3;++p)ggml_backend_tensor_set(weights3[p],alternate[p].data(),size_t(76)*weights3[p]->nb[2],alternate[p].size());
  run();ggml_backend_tensor_get(out,expected.data(),0,expected.size()*4);
  assert(std::memcmp(reference.data(),expected.data(),expected.size()*4)!=0);
  for(int p=0;p<3;++p){ggml_backend_tensor_set(weights3[p],original[p].data(),size_t(76)*weights3[p]->nb[2],original[p].size());pointers[p][76]=independently_owned[p]->data;}
  publish();for(int replay=0;replay<3;++replay){run();ggml_backend_tensor_get(out,result.data(),0,result.size()*4);assert(std::memcmp(result.data(),expected.data(),result.size()*4)==0);}
  // A null selected down pointer must not silently read canonical weights.
  pointers[2][76]=nullptr;publish();run();ggml_backend_tensor_get(out,result.data(),0,result.size()*4);
  for(int t=0;t<N;++t){bool invalid=std::find(routes.begin()+R*t,routes.begin()+R*(t+1),76)!=routes.begin()+R*(t+1);
    for(int k=0;k<K;++k)assert(invalid?std::isnan(result[size_t(t)*K+k]):std::isfinite(result[size_t(t)*K+k]));}
  for(int p=0;p<3;++p)pointers[p][76]=static_cast<const unsigned char*>(weights3[p]->data)+size_t(76)*weights3[p]->nb[2];
  publish();run();ggml_backend_tensor_get(out,result.data(),0,result.size()*4);assert(std::memcmp(result.data(),reference.data(),result.size()*4)==0);
  std::puts("PASS independent gate/up/down payloads, original canonical unchanged, allthree publication, three graph replays, null entry failclosed, canonical restoration");
 }
 for(int i=0;i<3;i++)run();std::vector<double>times;
 for(int i=0;i<7;i++){auto t=std::chrono::steady_clock::now();run();times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());}std::sort(times.begin(),times.end());
 std::vector<float>got(size_t(K)*N);ggml_backend_tensor_get(out,got.data(),0,got.size()*4);uint64_t hash=14695981039346656037ull;bool finite=true;for(float v:got){uint32_t bits;memcpy(&bits,&v,4);hash^=bits;hash*=1099511628211ull;finite&=std::isfinite(v);}
 if(expose){std::vector<float>hidden(size_t(H)*R*N);ggml_backend_tensor_get(mid,hidden.data(),0,hidden.size()*4);uint64_t h=14695981039346656037ull;bool f=true;for(float v:hidden){uint32_t bits;memcpy(&bits,&v,4);h^=bits;h*=1099511628211ull;f&=std::isfinite(v);}printf("hidden_fnv64=%016llx finite=%d limit=%.9g\n",(unsigned long long)h,f,limit);if(!f)return 7;}
 printf("{\"whole_ffn\":true,\"N\":%d,\"skew\":%s,\"median_ms\":%.6f,\"min_ms\":%.6f,\"output_fnv64\":\"%016llx\",\"finite\":%s,\"samples\":[",N,skew?"true":"false",times[3],times.front(),(unsigned long long)hash,finite?"true":"false");
 for(int i=0;i<512;i++){if(i)printf(",");printf("%.9g",got[size_t(uint64_t(i)*15485863%got.size())]);}printf("]}\n");
 ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(ctx),ggml_get_mem_size(ctx));
 if(preferred)for(auto base:bases)ggml_cuda_ds41_unregister_expert_pointers(base);
 ggml_backend_buffer_free(extra_buffer);ggml_free(extra);
 ggml_backend_buffer_free(buffer);ggml_backend_buffer_free(wb);ggml_free(ctx);ggml_backend_free(backend);ggml_quantize_free();return finite?0:1;
}
