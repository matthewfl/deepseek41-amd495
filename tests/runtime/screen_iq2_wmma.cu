// Standalone diagnostic, not a production dispatch or correctness oracle.
// Build with hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20 and
// ggml/src plus ggml/include paths. No model weights are loaded.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_batched_mixed_ffn.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <random>
#include <vector>
#define CK(x) do { auto status=(x); if(status!=hipSuccess){fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(status));std::abort();}}while(0)

// Reuse Gufo's existing signed-int8 WMMA primitive/layout. IQ2/Q8 integer
// products and per32 ls/8 truncation are preserved; F32 block association differs.
#include "ggml-cuda/mmb-w8a8.cuh"
namespace ds41_mixed {
static __device__ __forceinline__ void iq2_frag(const block_iq2_xxs *weights,int segment,mw8_i4 &lo,mw8_i4 &hi,float &d,int &ls){
 uint2 aux;memcpy(&aux,weights->qs+4*(segment%8),8);
 const uint8_t *codes=reinterpret_cast<const uint8_t*>(&aux.x);
 #pragma unroll
 for(int k=0;k<4;++k){
  const uint2 v=reinterpret_cast<const uint2*>(iq2xxs_grid)[codes[k]];
  const uint2 signs=ksigns_perm_bits((aux.y>>(7*k))&127u);
  const int a=__builtin_amdgcn_perm(0x01010100u-v.x,v.x,signs.x|0x03020100u);
  const int b=__builtin_amdgcn_perm(0x01010100u-v.y,v.y,signs.y|0x03020100u);
  if(k<2){lo[2*k]=a;lo[2*k+1]=b;}else{hi[2*k-4]=a;hi[2*k-3]=b;}
 }
 d=__half2float(weights->d);ls=int(aux.y>>27)|1;
}
static __global__ void __launch_bounds__(128) compact_gate_up_wmma(const uint64_t *pointers,const uint8_t *formats,const int32_t *ids,const block_q8_1 *input,float *hidden,int dim,int inter,int routes,int input_rows,int experts,float limit){
 const int wave=threadIdx.x/32,lane=threadIdx.x%32,sl=lane%16,hl=lane/16;
 const int row=blockIdx.x*64+wave*16+sl,slot=blockIdx.y;
 const int expert=ids[slot];if(expert<0||expert>=experts||formats[expert]!=16)return;
 const auto *gate=reinterpret_cast<const block_iq2_xxs*>(pointers[expert])+size_t(row)*(dim/256);
 const auto *up=reinterpret_cast<const block_iq2_xxs*>(pointers[experts+expert])+size_t(row)*(dim/256);
 const auto *x=input+(slot%input_rows)*(dim/32);float ga=0.f,ua=0.f;
 for(int segment=0;segment<dim/32;++segment){
  mw8_i4 g0,g1,u0,u1,b0,b1;float dg,du;int lg,lu;
  iq2_frag(gate+segment/8,segment,g0,g1,dg,lg);iq2_frag(up+segment/8,segment,u0,u1,du,lu);
  memcpy(&b0,x[segment].qs,16);memcpy(&b1,x[segment].qs+16,16);
  mw8_i8 cg={},cu={};cg=mw8_wmma(g0,b0,cg);cg=mw8_wmma(g1,b1,cg);cu=mw8_wmma(u0,b0,cu);cu=mw8_wmma(u1,b1,cu);
  const float dx=__low2float(x[segment].ds);
  int gv=0,uv=0;
  #pragma unroll
  for(int l=0;l<8;++l)if(l==sl/2){gv=cg[l];uv=cu[l];}
  gv=__shfl(gv,sl+16*(sl%2),32);uv=__shfl(uv,sl+16*(sl%2),32);
  ga+=(dg*dx)*float(gv*lg/8);ua+=(du*dx)*float(uv*lu/8);
 }
 if(hl==0 && row<inter)hidden[slot*inter+row]=ggml_cuda_op_swiglu_ds4_single(ga,ua,limit);
}
inline hipError_t launch_wmma(const uint64_t * pointers,const uint8_t * formats,
 const int32_t * ids,const float * input,const float * routing,float * output,
 Workspace w,int dim,int inter,int routes,int experts,int64_t output_stride,
 float limit,hipStream_t stream) {
 if(!pointers||!formats||!ids||!input||!routing||!output||!w.q8_input||!w.q8_hidden||
 !w.gate||!w.up||!w.hidden||!w.routed||!w.native_activation||!w.native_hidden||
 !w.native_quantized||!w.native_output||dim<256||dim>8192||dim%256||inter<256||
 inter>8192||inter%256||routes<1||routes>32||experts<1||output_stride<dim||
 !std::isfinite(limit)||limit<=0)return hipErrorInvalidValue;
 initialize_output<<<(routes*dim+255)/256,256,0,stream>>>(output,formats,ids,dim,routes,experts,output_stride);
 auto error=hipGetLastError();if(error!=hipSuccess)return error;
 // Quantize shared input ONCE, then reuse existing library dot products twice.
 ds41_iq1::quantize_rows<<<dim3((dim+127)/128,routes),128,0,stream>>>(input,static_cast<block_q8_1*>(w.q8_input),dim,routes,dim);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 compact_gate_up_wmma<<<dim3((inter+63)/64,routes),128,0,stream>>>(pointers,formats,ids,
 static_cast<const block_q8_1*>(w.q8_input),w.hidden,dim,inter,routes,routes,experts,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128,0,stream>>>(w.hidden,static_cast<block_q8_1*>(w.q8_hidden),inter,routes,inter);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_q2_k_four_rows<16><<<dim3((dim+15)/16,routes),128,0,stream>>>(pointers+2*experts,formats,ids,
 static_cast<const block_q8_1*>(w.q8_hidden),output,inter,dim,routes,routes,experts,output_stride,routing);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 prepare_native<<<dim3((dim+127)/128,routes),128,0,stream>>>(pointers,formats,ids,w.routed,input,w.native_activation,dim,experts,routes);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 routed<4,true><<<dim3((inter+7)/8,routes),128,0,stream>>>(w.routed,w.routed+routes,w.routed+3*routes,w.routed+4*routes,w.native_activation,routing,w.native_hidden,inter,dim,dim,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::quantize_hidden<<<(routes*inter+127)/128,128,0,stream>>>(w.native_hidden,w.native_quantized,formats,ids,inter,routes,experts);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 routed<4,false><<<dim3((dim+7)/8,routes),128,0,stream>>>(w.routed+2*routes,nullptr,w.routed+5*routes,nullptr,w.native_quantized,nullptr,w.native_output,dim,inter,inter,0);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::copy_outputs<<<(routes*dim+127)/128,128,0,stream>>>(w.native_output,output,formats,ids,dim,routes,experts,output_stride);
 return hipGetLastError();
}
}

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
 // Independent compact + native allocations substantially exceed L2. Every expert
 // has independent payload ownership; hot versions also retain independent scales.
 for(int e=0;e<E;++e)for(int p=0;p<3;++p){compact[e][p]=make(size_t(D)*H/256*(p==2?84:66),16,p,false);
  if(e%16==0){native[e][p]=make(size_t(D)*H/2,4,p,false);native[e][p+3]=make(size_t(D)*H/32,4,p,true);}}
 void*work;CK(hipMalloc(&work,8<<20));
 std::vector<float>input(30*D),routing(30,1.f/6);for(auto&v:input)v=(int(rng()%2001)-1000)*.0005f;
 for(int t=0;t<5;++t)for(int r=1;r<R;++r)std::copy(input.begin()+t*R*D,input.begin()+t*R*D+D,input.begin()+(t*R+r)*D);
 auto *dx=upload(input);auto *dr=upload(routing);float*dy;CK(hipMalloc(&dy,30*D*4));
 hipEvent_t start,stop;CK(hipEventCreate(&start));CK(hipEventCreate(&stop));
 puts("q,case,trial,compact_routes,native_routes,payload_MB,pipeline_ms,wmma_ms,effective_pipeline_GBs,effective_wmma_GBs,checksum_exact");
 for(int q:{2,3,4})for(int mixed:{0})for(int trial=0;trial<3;++trial){
  if(const char*selected=std::getenv("DS41_SCREEN_Q"))if(q!=std::atoi(selected))continue;
  const int routes=q*R;std::vector<int32_t>ids(routes);std::vector<uint8_t>formats(E,16);std::vector<uint64_t>pointers(6*E);
  // Rotating sets defeat a single warm expert cache; mixed averages one native
  // route per16 slots, close to observed349/5760 (6.06%).
  for(int e=0;e<E;++e){const bool hot=mixed&&e%16==0;formats[e]=hot?4:16;for(int p=0;p<6;++p)pointers[p*E+e]=(hot?native[e][p]:compact[e][p]).address;}
  std::vector<Chunk>chunks;size_t bytes=0;int hot_count=0;
  for(int i=0;i<routes;++i){int e=(trial*19+i)%E;ids[i]=e;const bool hot=formats[e]==4;hot_count+=hot;
   for(int p=0;p<(hot?6:3);++p){const auto &v=(hot?native[e][p]:compact[e][p]);bytes+=v.bytes;chunks.insert(chunks.end(),v.chunks.begin(),v.chunks.end());}}
  auto *dp=upload(pointers);auto *df=upload(formats);auto *di=upload(ids);auto *dc=upload(chunks);uint32_t*sink;CK(hipMalloc(&sink,chunks.size()*4*sizeof(uint32_t)));
  auto w=ds41_mixed::workspace_from_buffer(work,D,H,routes);w.q8_input=(uint8_t*)work+(4<<20);w.native_activation=(unsigned short*)((uint8_t*)work+(5<<20));
  auto pipeline=[&](){CK(ds41_mixed::launch_batched(dp,df,di,dx,dr,dy,w,D,H,routes,E,D,10,0));};
  auto checksum=[&](){payload_checksum<<<chunks.size(),128>>>(dc,sink);CK(hipGetLastError());};
  checksum();std::vector<uint32_t>result(chunks.size()*4);CK(hipMemcpy(result.data(),sink,result.size()*4,hipMemcpyDeviceToHost));
  for(size_t c=0;c<chunks.size();++c)assert((result[c*4]^result[c*4+1]^result[c*4+2]^result[c*4+3])==chunks[c].expected);
  pipeline();std::vector<float>output(routes*D);CK(hipMemcpy(output.data(),dy,output.size()*4,hipMemcpyDeviceToHost));for(float x:output)assert(std::isfinite(x));
  auto load=[&](){CK(ds41_mixed::launch_wmma(dp,df,di,dx,dr,dy,w,D,H,routes,E,D,10,0));};
  load();std::vector<float>candidate(output.size());CK(hipMemcpy(candidate.data(),dy,candidate.size()*4,hipMemcpyDeviceToHost));double error=0,energy=0,maxabs=0;for(size_t i=0;i<output.size();++i){assert(std::isfinite(candidate[i]));double delta=double(candidate[i])-output[i];error+=delta*delta;energy+=double(output[i])*output[i];maxabs=std::max(maxabs,std::abs(delta));}fprintf(stderr,"numerics q%d trial%d NMSE%.12g maxabs%.12g\n",q,trial,error/std::max(energy,1e-30),maxabs);assert(error/std::max(energy,1e-30)<1e-6);
  double times[2];for(int order=0;order<2;++order){const int mode=(trial+order)%2;
   CK(hipEventRecord(start));for(int repeat=0;repeat<5;++repeat){if(mode)load();else pipeline();}CK(hipEventRecord(stop));CK(hipEventSynchronize(stop));float ms;CK(hipEventElapsedTime(&ms,start,stop));times[mode]=ms/5;}
  printf("%d,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.3f,%.3f,1\n",q,mixed?"mixed6pct":"compact",trial,routes-hot_count,hot_count,bytes/1e6,times[0],times[1],bytes/times[0]/1e6,bytes/times[1]/1e6);fflush(stdout);
  for(void*p:{(void*)dp,(void*)df,(void*)di,(void*)dc,(void*)sink})CK(hipFree(p));
 }
 CK(hipEventDestroy(start));CK(hipEventDestroy(stop));for(void*p:{work,(void*)dx,(void*)dr,(void*)dy})CK(hipFree(p));for(auto*p:allocations)CK(hipFree(p));
}
