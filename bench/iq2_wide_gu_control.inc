// Appended to an immutable private copy of production mmb.cu; no backend changes.
#include "ggml-quants.h"
#include <hip/hip_bfloat16.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#define CK(x) do{auto status=(x);if(status!=hipSuccess)throw std::runtime_error(hipGetErrorString(status));}while(0)
struct Allocation{void*p=nullptr;Allocation(size_t bytes){CK(hipMalloc(&p,bytes));}~Allocation(){hipFree(p);}};
__global__ void control_decode(const uint8_t *q,uint16_t *out,int rows,int K){
 int row=blockIdx.x,ks=blockIdx.y;int lane=threadIdx.x;
 if(lane<8 && row<rows)mmb_decode_slice<GGML_TYPE_IQ2_XXS>(q+size_t(row)*mmb_row_bytes<32+GGML_TYPE_IQ2_XXS>(K),ks*64,out+size_t(row)*K+ks*64,lane);
}
static double event_ms(const std::function<void()>&fn,int reps=5){hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));fn();CK(hipDeviceSynchronize());std::vector<float> times;for(int i=0;i<reps;i++){CK(hipEventRecord(a));fn();CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));times.push_back(ms);}std::sort(times.begin(),times.end());CK(hipEventDestroy(a));CK(hipEventDestroy(b));return times[times.size()/2];}

__global__ void gather_route_bf16(const uint16_t*x,uint16_t*packed,const int*ids,int rows,int K){
 const size_t packet=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(packet>=size_t(rows)*K/8)return;
 const int row=packet/(K/8),col=packet%(K/8);((uint4*)packed)[packet]=((const uint4*)x)[size_t(ids[row])*(K/8)+col];
}
__global__ void __launch_bounds__(MMB_NT,2) packed_wide_gu(const uint8_t*g,const uint8_t*u,size_t bytes,const uint16_t*x,uint16_t*out,
 const int*dst,const int*bounds,const uint32_t*desc,int M,int K){
 __shared__ __align__(16) uint16_t ag[64*MMB_LDS_STRIDE],au[64*MMB_LDS_STRIDE],bs[256*MMB_LDS_STRIDE];
 const unsigned d=desc[blockIdx.y];const int e=d&65535,j=d>>16,r0=bounds[e]+j*256,cnt=bounds[e+1]-r0,m0=blockIdx.x*64;
 const size_t rowbytes=mmb_row_bytes<32+GGML_TYPE_IQ2_XXS>(K);
 packed_tile_gemm_glu<64,256,32,64,32+GGML_TYPE_IQ2_XXS,true,true>(g+e*bytes+m0*rowbytes,u+e*bytes+m0*rowbytes,rowbytes,M-m0,x+size_t(r0)*K,K,
  [&](int i){return i;},nullptr,out,false,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,ag,au,bs,10.f);
}

int main()try{
 constexpr int E=8,K=5120,M=2304,N=32768;constexpr size_t elements=size_t(E)*M*K;const size_t qb=ggml_row_size(GGML_TYPE_IQ2_XXS,K)*M;
 std::vector<uint8_t> qg(qb*E),qu(qb*E);std::mt19937 rng(495);for(auto*p:{&qg,&qu}){for(auto&v:*p)v=uint8_t(rng());for(int e=0;e<E;e++){auto scale=ggml_fp32_to_fp16(.0005f+(e+48)*.0000005f);for(size_t j=size_t(e)*qb;j<size_t(e+1)*qb;j+=sizeof(block_iq2_xxs))std::memcpy(p->data()+j,&scale,2);}}
 Allocation g(qb*E),u(qb*E),bg(elements*2),bu(elements*2),x(size_t(N)*K*2);CK(hipMemcpy(g.p,qg.data(),qg.size(),hipMemcpyHostToDevice));CK(hipMemcpy(u.p,qu.data(),qu.size(),hipMemcpyHostToDevice));
 std::vector<hip_bfloat16> hx(size_t(N)*K);std::uniform_real_distribution<float> random(-.1f,.1f);for(auto&v:hx)v=hip_bfloat16(random(rng));CK(hipMemcpy(x.p,hx.data(),hx.size()*2,hipMemcpyHostToDevice));
 auto decode=[&]{control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(g.p),static_cast<uint16_t*>(bg.p),E*M,K);control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(u.p),static_cast<uint16_t*>(bu.p),E*M,K);CK(hipGetLastError());};decode();CK(hipDeviceSynchronize());
 // Every expanded BF16 word is checked against independent CPU row decoding.
 std::vector<uint16_t> words(elements);std::vector<float> row(K);size_t checked=0;
 for(int p=0;p<2;p++){CK(hipMemcpy(words.data(),p?bu.p:bg.p,elements*2,hipMemcpyDeviceToHost));const auto&quant=p?qu:qg;for(int r=0;r<E*M;r++){dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(quant.data()+size_t(r)*qb/M),row.data(),K);for(int k=0;k<K;k++){auto expected=ggml_fp32_to_bf16(row[k]);if(words[size_t(r)*K+k]!=expected.bits)throw std::runtime_error("expanded BF16 word mismatch");checked++;}}}

 for(int total:{16384,32768}){
  const int per_stream=total/4,Q=total*6/384;std::vector<std::vector<int>>selected(E);
  for(int s=0;s<4;++s)for(int t=0;t<per_stream;++t)for(int route=0;route<6;++route){const int expert=(t*6+route+s*17)%384;if(expert>=48&&expert<56)selected[expert-48].push_back(s*per_stream+t);}
  std::vector<int>bounds{0},src,dst;std::vector<uint32_t>old_desc,new_desc;
  for(int e=0;e<E;++e){if(int(selected[e].size())!=Q)throw std::runtime_error("actual uniform roster count mismatch");for(int token:selected[e]){src.push_back(token);dst.push_back(dst.size());}bounds.push_back(src.size());for(int j=0;j<Q;j+=128)old_desc.push_back(e|unsigned(j/128)<<16);for(int j=0;j<Q;j+=256)new_desc.push_back(e|unsigned(j/256)<<16);}
  Allocation ds(src.size()*4),dd(dst.size()*4),db(bounds.size()*4),od(old_desc.size()*4),nd(new_desc.size()*4),packed(src.size()*K*2),gold(src.size()*M*2),got(src.size()*M*2),bf(src.size()*M*2);
  CK(hipMemcpy(ds.p,src.data(),src.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(dd.p,dst.data(),dst.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(db.p,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(od.p,old_desc.data(),old_desc.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(nd.p,new_desc.data(),new_desc.size()*4,hipMemcpyHostToDevice));
  auto gather=[&](){gather_route_bf16<<<(src.size()*K/8+255)/256,256>>>((uint16_t*)x.p,(uint16_t*)packed.p,(int*)ds.p,src.size(),K);CK(hipGetLastError());};
  auto baseline=[&](){mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<dim3(M/128,old_desc.size()),MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,nullptr,nullptr,qb,(uint16_t*)x.p,nullptr,(uint16_t*)gold.p,false,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)od.p,M,K,10.f);CK(hipGetLastError());};
  auto candidate=[&](){packed_wide_gu<<<dim3(M/64,new_desc.size()),MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)packed.p,(uint16_t*)got.p,(int*)dd.p,(int*)db.p,(uint32_t*)nd.p,M,K);CK(hipGetLastError());};
  baseline();gather();candidate();mmb_routed_glu_kernel<128,128,32,64,2,true><<<dim3(M/128,old_desc.size()),MMB_NT>>>((uint8_t*)bg.p,(uint8_t*)bu.p,nullptr,nullptr,size_t(M)*K*2,(uint16_t*)x.p,nullptr,(uint16_t*)bf.p,false,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)od.p,M,K,10.f);CK(hipDeviceSynchronize());
  std::vector<uint16_t>a(src.size()*M),b(a.size()),c(a.size()),px(src.size()*K);CK(hipMemcpy(a.data(),gold.p,a.size()*2,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),got.p,b.size()*2,hipMemcpyDeviceToHost));CK(hipMemcpy(c.data(),bf.p,c.size()*2,hipMemcpyDeviceToHost));CK(hipMemcpy(px.data(),packed.p,px.size()*2,hipMemcpyDeviceToHost));
  if(a!=b||a!=c)throw std::runtime_error("full BF16 hidden output mismatch");for(size_t i=0;i<px.size();++i){uint16_t raw;memcpy(&raw,&hx[size_t(src[i/K])*K+i%K],2);if(raw!=px[i])throw std::runtime_error("packedinput word mismatch");}for(uint16_t word:b){unsigned raw=unsigned(word)<<16;float value;memcpy(&value,&raw,4);if(!std::isfinite(value))throw std::runtime_error("nonfinite hidden");}
  auto res=[&](const void*fn,const char*name){hipFuncAttributes at{};int active=0;CK(hipFuncGetAttributes(&at,fn));CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,fn,MMB_NT,0));printf("RESOURCE %s VGPR%d LDS%zu local%zu active_blocks_CU%d\n",name,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,active);};
  res((const void*)packed_wide_gu,"BM64BN256packed");res((const void*)mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>,"BM128BN128gather");
  printf("CHECK total%d Q%d real4stream_uniform1 hidden_words%zu full_bitexact1 CPUverified_BF16_weight_words%zu packed_input_words%zu packet_copy_exact1 packed_bytes%zu old_weightNtiles%zu new_weightNtiles%zu mathP16_perexpert%d\n",total,Q,b.size(),checked,px.size(),px.size()*2,old_desc.size(),new_desc.size(),16*((Q+15)/16));fflush(stdout);
  if(std::getenv("DS41_WIDE_COUNTER_ONLY")){printf("COUNTER_ONLY total%d Q%d qualified_before_timing1\n",total,Q);fflush(stdout);continue;}
  std::vector<double>times[3];for(int pass=0;pass<4;++pass)for(int j=0;j<3;++j){int mode=(pass+j)%3;times[mode].push_back(event_ms([&]{if(mode==0)baseline();else{if(mode==2)gather();candidate();}}));}
  for(auto&v:times)std::sort(v.begin(),v.end());const double gather_ms=event_ms(gather);
  printf("WIDE total%d Q%d baseline_GU_ms%.9g packed_GU_ms%.9g gather_plus_GU_ms%.9g gather_only_ms%.9g primary_ratio%.9g secondary_ratio%.9g GU_ops%.0f no_time_subtraction1 no_server_claim1\n",total,Q,times[0][2],times[1][2],times[2][2],gather_ms,times[0][2]/times[2][2],times[0][2]/times[1][2],4.*M*K*src.size());fflush(stdout);
 }
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
