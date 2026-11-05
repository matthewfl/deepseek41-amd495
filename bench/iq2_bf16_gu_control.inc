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
int main()try{
 constexpr int E=8,K=5120,M=2304,N=8192;constexpr size_t elements=size_t(E)*M*K;const size_t qb=ggml_row_size(GGML_TYPE_IQ2_XXS,K)*M;
 std::vector<uint8_t> qg(qb*E),qu(qb*E);std::mt19937 rng(495);for(auto*p:{&qg,&qu}){for(auto&v:*p)v=uint8_t(rng());for(int e=0;e<E;e++){auto scale=ggml_fp32_to_fp16(.0005f+(e+48)*.0000005f);for(size_t j=size_t(e)*qb;j<size_t(e+1)*qb;j+=sizeof(block_iq2_xxs))std::memcpy(p->data()+j,&scale,2);}}
 Allocation g(qb*E),u(qb*E),bg(elements*2),bu(elements*2),x(size_t(N)*K*2);CK(hipMemcpy(g.p,qg.data(),qg.size(),hipMemcpyHostToDevice));CK(hipMemcpy(u.p,qu.data(),qu.size(),hipMemcpyHostToDevice));
 std::vector<hip_bfloat16> hx(size_t(N)*K);std::uniform_real_distribution<float> random(-.1f,.1f);for(auto&v:hx)v=hip_bfloat16(random(rng));CK(hipMemcpy(x.p,hx.data(),hx.size()*2,hipMemcpyHostToDevice));
 auto decode=[&]{control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(g.p),static_cast<uint16_t*>(bg.p),E*M,K);control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(u.p),static_cast<uint16_t*>(bu.p),E*M,K);CK(hipGetLastError());};decode();CK(hipDeviceSynchronize());
 // Every expanded BF16 word is checked against independent CPU row decoding.
 std::vector<uint16_t> words(elements);std::vector<float> row(K);size_t checked=0;
 for(int p=0;p<2;p++){CK(hipMemcpy(words.data(),p?bu.p:bg.p,elements*2,hipMemcpyDeviceToHost));const auto&quant=p?qu:qg;for(int r=0;r<E*M;r++){dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(quant.data()+size_t(r)*qb/M),row.data(),K);for(int k=0;k<K;k++){auto expected=ggml_fp32_to_bf16(row[k]);if(words[size_t(r)*K+k]!=expected.bits)throw std::runtime_error("expanded BF16 word mismatch");checked++;}}}
 for(bool hot:{false,true}){
  std::vector<std::vector<int>> selected(E);for(int s=0;s<4;s++)for(int t=0;t<2048;t++)for(int r=0;r<6;r++){int expert=hot?(r<4?(t*4+r+s*17)%96:96+(t*2+r-4+s*41)%288):(t*6+r+s*17)%384;if(expert>=48&&expert<56)selected[expert-48].push_back(s*2048+t);}
  std::vector<int> bounds(1,0),src,dst;std::vector<uint32_t> desc;int minimum=10000,maximum=0;for(int e=0;e<E;e++){minimum=std::min(minimum,int(selected[e].size()));maximum=std::max(maximum,int(selected[e].size()));for(int token:selected[e]){src.push_back(token);dst.push_back(dst.size());}bounds.push_back(src.size());for(int j=0;j<int(selected[e].size());j+=128)desc.push_back(uint32_t(e)|uint32_t(j/128)<<16);}
  Allocation ds(src.size()*4),dd(dst.size()*4),db(bounds.size()*4),de(desc.size()*4),compact(size_t(src.size())*M*4),expanded(size_t(src.size())*M*4);CK(hipMemcpy(ds.p,src.data(),src.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(dd.p,dst.data(),dst.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(db.p,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(de.p,desc.data(),desc.size()*4,hipMemcpyHostToDevice));
  auto launch=[&](bool bf){dim3 grid(M/128,desc.size());if(bf)mmb_routed_glu_kernel<128,128,32,64,2,true><<<grid,MMB_NT>>>(static_cast<uint8_t*>(bg.p),static_cast<uint8_t*>(bu.p),nullptr,nullptr,size_t(M)*K*2,static_cast<uint16_t*>(x.p),static_cast<float*>(expanded.p),nullptr,true,static_cast<int*>(ds.p),static_cast<int*>(dd.p),static_cast<int*>(db.p),static_cast<uint32_t*>(de.p),M,K,10.f);else mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<grid,MMB_NT>>>(static_cast<uint8_t*>(g.p),static_cast<uint8_t*>(u.p),nullptr,nullptr,qb,static_cast<uint16_t*>(x.p),static_cast<float*>(compact.p),nullptr,true,static_cast<int*>(ds.p),static_cast<int*>(dd.p),static_cast<int*>(db.p),static_cast<uint32_t*>(de.p),M,K,10.f);CK(hipGetLastError());};
  launch(false);launch(true);CK(hipDeviceSynchronize());std::vector<float>a(src.size()*M),b(a.size());CK(hipMemcpy(a.data(),compact.p,a.size()*4,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),expanded.p,b.size()*4,hipMemcpyDeviceToHost));for(size_t i=0;i<a.size();i++)if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("nonfinite output");if(std::memcmp(a.data(),b.data(),a.size()*4))throw std::runtime_error("GU outputs not bitwise equal");
  std::vector<double> tm[3];for(int pass=0;pass<4;pass++)for(int j=0;j<3;j++){int mode=(j+pass)%3;tm[mode].push_back(event_ms([&]{if(mode==2)decode();launch(mode!=0);}));}for(auto&v:tm)std::sort(v.begin(),v.end());double codec=event_ms(decode);std::printf("RESULT roster=%s original_total_rows=8192 experts=48..55 selected_routes=%zu count_min=%d count_max=%d descriptors=%zu compact_GU_ms=%.9g predecoded_GU_ms=%.9g decode_plus_GU_ms=%.9g decode_only_ms=%.9g bitexact=1 output_bytes=%zu checked_BF16_words=%zu expanded_bytes=%zu compact_bytes=%zu ops=%.0f native_and_unselected_work=excluded_symmetrically no_fullpipeline_claim=1\n",hot?"hot":"uniform",src.size(),minimum,maximum,desc.size(),tm[0][2],tm[1][2],tm[2][2],codec,a.size()*4,checked,elements*4,qb*E*2,4.*M*K*src.size());fflush(stdout);
 }
 return 0;
}catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 1;}
