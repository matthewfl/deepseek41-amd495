// Standalone diagnostic, not a production dispatch or correctness oracle.
// Build with hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 and
// ggml/src plus ggml/include paths. No model weights are loaded.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_batched_mixed_ffn.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#define CK(x) do { auto status=(x); if(status!=hipSuccess){fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(status));std::abort();}}while(0)
#include "native_capped_prototype.cuh"
constexpr int D=5120,H=2304,R=6,E=30,CHUNK=8192;
struct Chunk { const uint4 *data; int vectors; uint32_t expected; };
// Four independent warp sinks preserve every loaded bit, without atomics or
// a CTA barrier. Every payload byte is covered exactly once per route.
static __global__ void payload_checksum(const Chunk *chunks,uint32_t *sink) {
 const auto c=chunks[blockIdx.x];uint32_t value=0;
 for(int i=threadIdx.x;i<c.vectors;i+=blockDim.x){const uint4 v=c.data[i];value^=v.x^v.y^v.z^v.w;}
 for(int offset=16;offset;offset/=2)value^=__shfl_xor(value,offset,32);
 if(threadIdx.x%32==0)sink[blockIdx.x*4+threadIdx.x/32]=value;
}
template<class T>T* upload(const std::vector<T>&v){T*p;CK(hipMalloc(&p,v.size()*sizeof(T)));CK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));return p;}
struct Payload {std::vector<Chunk> chunks;uint64_t address=0;size_t bytes=0;};
int main(){
 cap_tiles=std::getenv("DS41_CAP_TILES")?atoi(std::getenv("DS41_CAP_TILES")):64;cap_skip=std::getenv("DS41_CAP_SKIP")!=nullptr;
 std::mt19937 rng(495);std::vector<void*>allocations;std::array<std::array<Payload,6>,E> compact,native;
 auto make=[&](size_t bytes,int codec,int projection,bool scale_table){
  std::vector<uint8_t>host(bytes);for(auto &v:host)v=uint8_t(rng());
  if(scale_table)std::fill(host.begin(),host.end(),121);
  if(codec==16){auto scale=__float2half(.002f);const int stride=projection==2?84:66;
   for(size_t at=0;at<bytes;at+=stride){memcpy(host.data()+at+(projection==2?80:0),&scale,2);if(projection==2)memcpy(host.data()+at+82,&scale,2);}}
  auto *gpu=upload(host);allocations.push_back(gpu);Payload p;p.address=uint64_t(gpu);p.bytes=bytes;
  for(size_t at=0;at<bytes;at+=CHUNK){const size_t n=std::min(size_t(CHUNK),bytes-at);assert(n%16==0);uint32_t expected=0;
   for(size_t i=at;i<at+n;i+=4){uint32_t value;memcpy(&value,host.data()+i,4);expected^=value;}
   p.chunks.push_back({reinterpret_cast<uint4*>(gpu+at),int(n/16),expected});}return p;
 };
 // ~1.0GB compact + native allocations: substantially exceeds L2. Every expert
 // has independent payload ownership; hot versions also retain independent scales.
 for(int e=0;e<E;++e)for(int p=0;p<3;++p){compact[e][p]=make(size_t(D)*H/256*(p==2?84:66),16,p,false);
  {native[e][p]=make(size_t(D)*H/2,4,p,false);native[e][p+3]=make(size_t(D)*H/32,4,p,true);}}
 void*work;CK(hipMalloc(&work,8<<20));
 std::vector<float>input(30*D),routing(30,1.f/6);for(auto&v:input)v=(int(rng()%2001)-1000)*.0005f;
 for(int t=0;t<5;++t)for(int r=1;r<R;++r)std::copy(input.begin()+t*R*D,input.begin()+t*R*D+D,input.begin()+(t*R+r)*D);
 auto *dx=upload(input);auto *dr=upload(routing);float*dy;CK(hipMalloc(&dy,30*D*4));
 hipEvent_t start,stop;CK(hipEventCreate(&start));CK(hipEventCreate(&stop));
 puts("q,case,trial,compact_routes,native_routes,payload_MB,pipeline_ms,candidate_ms,effective_pipeline_GBs,effective_candidate_GBs,checksum_exact");
 for(int q:{1,2,3,4,5})for(int mixed:{0,1,2})for(int trial=0;trial<3;++trial){
  const int routes=q*R;std::vector<int32_t>ids(routes);std::vector<uint8_t>formats(E,16);std::vector<uint64_t>pointers(6*E);
  // Rotating sets defeat a single warm expert cache; mixed averages one native
  // route per16 slots, close to observed349/5760 (6.06%).
  for(int e=0;e<E;++e){const bool hot=mixed==2||(mixed==1&&e%16==0);formats[e]=hot?4:16;for(int p=0;p<6;++p)pointers[p*E+e]=(hot?native[e][p]:compact[e][p]).address;}
  std::vector<Chunk>chunks;size_t bytes=0;int hot_count=0;
  for(int i=0;i<routes;++i){int e=(trial*19+i)%E;ids[i]=e;const bool hot=formats[e]==4;hot_count+=hot;
   for(int p=0;p<(hot?6:3);++p){const auto &v=(hot?native[e][p]:compact[e][p]);bytes+=v.bytes;chunks.insert(chunks.end(),v.chunks.begin(),v.chunks.end());}}
  auto *dp=upload(pointers);auto *df=upload(formats);auto *di=upload(ids);auto *dc=upload(chunks);uint32_t*sink;CK(hipMalloc(&sink,chunks.size()*4*sizeof(uint32_t)));
  auto w=ds41_mixed::workspace_from_buffer(work,D,H,routes);w.q8_input=(uint8_t*)work+(4<<20);w.native_activation=(unsigned short*)((uint8_t*)work+(5<<20));
  auto pipeline=[&](){if(q==1){CK(ds41_mixed::launch(dp,df,di,dx,dr,dy,w,D,H,routes,E,D,10,0));}else{CK(ds41_mixed::launch_batched(dp,df,di,dx,dr,dy,w,D,H,routes,E,D,10,0));}};
  auto checksum=[&](){payload_checksum<<<chunks.size(),128>>>(dc,sink);CK(hipGetLastError());};
  checksum();std::vector<uint32_t>result(chunks.size()*4);CK(hipMemcpy(result.data(),sink,result.size()*4,hipMemcpyDeviceToHost));
  for(size_t c=0;c<chunks.size();++c)assert((result[c*4]^result[c*4+1]^result[c*4+2]^result[c*4+3])==chunks[c].expected);
  pipeline();std::vector<float>output(routes*D);CK(hipMemcpy(output.data(),dy,output.size()*4,hipMemcpyDeviceToHost));for(float x:output)assert(std::isfinite(x));
  auto load=[&](){if(q==1){CK(ds41_mixed::launch_q1_capped(dp,df,di,dx,dr,dy,w,D,H,routes,E,D,10,0));}else{CK(ds41_mixed::launch_capped(dp,df,di,dx,dr,dy,w,D,H,routes,E,D,10,0));}};
  load();std::vector<float>candidate(output.size());CK(hipMemcpy(candidate.data(),dy,candidate.size()*4,hipMemcpyDeviceToHost));if(memcmp(candidate.data(),output.data(),output.size()*4)){fprintf(stderr,"MISMATCH q%d mode%d trial%d\n",q,mixed,trial);abort();}
  double times[2];for(int order=0;order<2;++order){const int mode=(trial+order)%2;
   CK(hipEventRecord(start));for(int repeat=0;repeat<5;++repeat){if(mode)load();else pipeline();}CK(hipEventRecord(stop));CK(hipEventSynchronize(stop));float ms;CK(hipEventElapsedTime(&ms,start,stop));times[mode]=ms/5;}
  float stage_ms[2];for(int mode=0;mode<2;++mode){
   CK(hipEventRecord(start));for(int rep=0;rep<50;++rep){
    if(q==1){if(mode){CK(ds41_fp4::launch_fp4_capped(dp,df,di,dx,dr,dy,w.routed,w.native_activation,w.native_hidden,w.native_quantized,w.native_output,D,H,routes,E,D,10,0));}else{CK(ds41_fp4::launch(dp,df,di,dx,dr,dy,w.routed,w.native_activation,w.native_hidden,w.native_quantized,w.native_output,D,H,routes,E,D,10,0));}}
    else if(mode){CK(ds41_mixed::stage_candidate(dp,df,di,dx,dr,dy,w,D,H,routes,E,D,10,0));}else{CK(ds41_mixed::stage_base(dp,df,di,dx,dr,dy,w,D,H,routes,E,D,10,0));}
   }CK(hipEventRecord(stop));CK(hipEventSynchronize(stop));CK(hipEventElapsedTime(stage_ms+mode,start,stop));stage_ms[mode]/=50;
  }fprintf(stderr,"native_stage q=%d mode=%d trial=%d baseline_ms=%.9f candidate_ms=%.9f\n",q,mixed,trial,stage_ms[0],stage_ms[1]);
  printf("%d,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.3f,%.3f,1\n",q,mixed==2?"native":mixed?"mixed6pct":"compact",trial,routes-hot_count,hot_count,bytes/1e6,times[0],times[1],bytes/times[0]/1e6,bytes/times[1]/1e6);fflush(stdout);
  for(void*p:{(void*)dp,(void*)df,(void*)di,(void*)dc,(void*)sink})CK(hipFree(p));
 }
 CK(hipEventDestroy(start));CK(hipEventDestroy(stop));for(void*p:{work,(void*)dx,(void*)dr,(void*)dy})CK(hipFree(p));for(auto*p:allocations)CK(hipFree(p));
}
