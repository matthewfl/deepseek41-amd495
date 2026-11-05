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
__global__ void control_decode(const uint8_t *q,uint16_t *out,int rows,int K,bool soa){
 int row=blockIdx.x,ks=blockIdx.y;int lane=threadIdx.x;
 if(lane<8 && row<rows){
  if(!soa)mmb_decode_slice<GGML_TYPE_IQ2_XXS>(q+size_t(row)*mmb_row_bytes<32+GGML_TYPE_IQ2_XXS>(K),ks*64,out+size_t(row)*K+ks*64,lane);
  else {const int expert=row/2304,r=row%2304;const auto*base=q+size_t(expert)*3041280;const auto*code=reinterpret_cast<const uint32_t*>(base+size_t(ks)*2304*16+r*16+(lane&1)*8);const unsigned x=code[0],y=code[1];const int il=lane>>1;const auto*grid=reinterpret_cast<const uint8_t*>(iq2xxs_grid+((x>>(8*il))&255));const auto signs=ksigns_iq2xs[(y>>(7*il))&127];const half scale=*reinterpret_cast<const half*>(base+size_t(K)*2304/4+(size_t(ks/4)*2304+r)*2);const float d=float(scale)*(0.5f+(y>>28))*0.25f;for(int j=0;j<8;j++)out[size_t(row)*K+ks*64+(lane&1)*32+il*8+j]=q4x_f2bf(d*grid[j]*(signs&kmask_iq2xs[j]?-1.f:1.f));}
 }

}
static double event_ms(const std::function<void()>&fn,int reps=5){hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));fn();CK(hipDeviceSynchronize());std::vector<float> times;for(int i=0;i<reps;i++){CK(hipEventRecord(a));fn();CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));times.push_back(ms);}std::sort(times.begin(),times.end());CK(hipEventDestroy(a));CK(hipEventDestroy(b));return times[times.size()/2];}
int main()try{
 constexpr int E=8,K=5120,M=2304,N=8192;constexpr size_t elements=size_t(E)*M*K;const size_t qb=ggml_row_size(GGML_TYPE_IQ2_XXS,K)*M;
 std::vector<uint8_t> qg(qb*E),qu(qb*E);std::mt19937 rng(495);for(auto*p:{&qg,&qu}){for(auto&v:*p)v=uint8_t(rng());for(int e=0;e<E;e++){auto scale=ggml_fp32_to_fp16(.0005f+(e+48)*.0000005f);for(size_t j=size_t(e)*qb;j<size_t(e+1)*qb;j+=sizeof(block_iq2_xxs))std::memcpy(p->data()+j,&scale,2);}}
 const auto packstart=std::chrono::steady_clock::now();
 auto pack=[&](const std::vector<uint8_t>&q){std::vector<uint8_t> v(q.size()),inverse(q.size());for(int e=0;e<E;e++)for(int row=0;row<M;row++)for(int block=0;block<K/256;block++){const size_t src=size_t(e)*qb+size_t(row)*(qb/M)+block*66;size_t scale=size_t(e)*qb+size_t(K)*M/4+(size_t(block)*M+row)*2;std::memcpy(v.data()+scale,q.data()+src,2);std::memcpy(inverse.data()+src,v.data()+scale,2);for(int j=0;j<4;j++){const size_t dst=size_t(e)*qb+(size_t(block*4+j)*M+row)*16;std::memcpy(v.data()+dst,q.data()+src+2+j*16,16);std::memcpy(inverse.data()+src+2+j*16,v.data()+dst,16);}}if(inverse!=q)throw std::runtime_error("inversepack mismatch");return v;};
 auto sg=pack(qg),su=pack(qu);double packms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-packstart).count();
 Allocation g(qb*E),u(qb*E),pg(qb*E),pu(qb*E),bg(elements*2),bu(elements*2),x(size_t(N)*K*2);CK(hipMemcpy(g.p,qg.data(),qg.size(),hipMemcpyHostToDevice));CK(hipMemcpy(u.p,qu.data(),qu.size(),hipMemcpyHostToDevice));auto uploadstart=std::chrono::steady_clock::now();CK(hipMemcpy(pg.p,sg.data(),sg.size(),hipMemcpyHostToDevice));CK(hipMemcpy(pu.p,su.data(),su.size(),hipMemcpyHostToDevice));double uploadms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-uploadstart).count();
 std::vector<hip_bfloat16> hx(size_t(N)*K);std::uniform_real_distribution<float> random(-.1f,.1f);for(auto&v:hx)v=hip_bfloat16(random(rng));CK(hipMemcpy(x.p,hx.data(),hx.size()*2,hipMemcpyHostToDevice));
 auto decode=[&]{control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(pg.p),static_cast<uint16_t*>(bg.p),E*M,K,true);control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(pu.p),static_cast<uint16_t*>(bu.p),E*M,K,true);CK(hipGetLastError());};decode();CK(hipDeviceSynchronize());
 // Every expanded BF16 word is checked against independent CPU row decoding.
 std::vector<uint16_t> words(elements);std::vector<float> row(K);size_t checked=0;
 for(int p=0;p<2;p++){CK(hipMemcpy(words.data(),p?bu.p:bg.p,elements*2,hipMemcpyDeviceToHost));const auto&quant=p?qu:qg;for(int r=0;r<E*M;r++){dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(quant.data()+size_t(r)*qb/M),row.data(),K);for(int k=0;k<K;k++){auto expected=ggml_fp32_to_bf16(row[k]);if(words[size_t(r)*K+k]!=expected.bits)throw std::runtime_error("expanded BF16 word mismatch");checked++;}}}
 for(bool hot:{false,true}){
  std::vector<std::vector<int>> selected(E);for(int s=0;s<4;s++)for(int t=0;t<2048;t++)for(int r=0;r<6;r++){int expert=hot?(r<4?(t*4+r+s*17)%96:96+(t*2+r-4+s*41)%288):(t*6+r+s*17)%384;if(expert>=48&&expert<56)selected[expert-48].push_back(s*2048+t);}
  std::vector<int> bounds(1,0),src,dst;std::vector<uint32_t> desc;int minimum=10000,maximum=0;for(int e=0;e<E;e++){minimum=std::min(minimum,int(selected[e].size()));maximum=std::max(maximum,int(selected[e].size()));for(int token:selected[e]){src.push_back(token);dst.push_back(dst.size());}bounds.push_back(src.size());for(int j=0;j<int(selected[e].size());j+=128)desc.push_back(uint32_t(e)|uint32_t(j/128)<<16);}
  Allocation ds(src.size()*4),dd(dst.size()*4),db(bounds.size()*4),de(desc.size()*4),compact(size_t(src.size())*M*4),expanded(size_t(src.size())*M*4);CK(hipMemcpy(ds.p,src.data(),src.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(dd.p,dst.data(),dst.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(db.p,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(de.p,desc.data(),desc.size()*4,hipMemcpyHostToDevice));
  auto launch=[&](bool bf){dim3 grid(M/128,desc.size());if(bf)mmb_routed_glu_kernel<128,128,32,64,148,true><<<grid,MMB_NT>>>(static_cast<uint8_t*>(pg.p),static_cast<uint8_t*>(pu.p),nullptr,nullptr,qb,static_cast<uint16_t*>(x.p),static_cast<float*>(expanded.p),nullptr,true,static_cast<int*>(ds.p),static_cast<int*>(dd.p),static_cast<int*>(db.p),static_cast<uint32_t*>(de.p),M,K,10.f);else mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<grid,MMB_NT>>>(static_cast<uint8_t*>(g.p),static_cast<uint8_t*>(u.p),nullptr,nullptr,qb,static_cast<uint16_t*>(x.p),static_cast<float*>(compact.p),nullptr,true,static_cast<int*>(ds.p),static_cast<int*>(dd.p),static_cast<int*>(db.p),static_cast<uint32_t*>(de.p),M,K,10.f);CK(hipGetLastError());};
  launch(false);launch(true);CK(hipDeviceSynchronize());std::vector<float>a(src.size()*M),b(a.size());CK(hipMemcpy(a.data(),compact.p,a.size()*4,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),expanded.p,b.size()*4,hipMemcpyDeviceToHost));for(size_t i=0;i<a.size();i++)if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("nonfinite output");if(std::memcmp(a.data(),b.data(),a.size()*4))throw std::runtime_error("GU outputs not bitwise equal");
  std::vector<double> tm[2];for(int mode:{0,1,1,0,1,0,0,1})tm[mode].push_back(event_ms([&]{launch(mode!=0);},7));for(auto&v:tm)std::sort(v.begin(),v.end());std::printf("RESULT roster=%s original_total_rows=8192 experts=48..55 selected_routes=%zu count_min=%d count_max=%d descriptors=%zu compact_GU_ms=%.9g SOA_GU_ms=%.9g bitexact=1 inversepack_exact=1 output_bytes=%zu checked_BF16_words=%zu same_encoded_bytes=%zu verification_BF16_temporary_bytes=%zu CPU_pack_and_inversecheck_ms=%.9g SOA_upload_ms=%.9g ops=%.0f native_and_unselected_work=excluded_symmetrically no_fullpipeline_claim=1\n",hot?"hot":"uniform",src.size(),minimum,maximum,desc.size(),tm[0][2],tm[1][2],a.size()*4,checked,qb*E*2,elements*4,packms,uploadms,4.*M*K*src.size());fflush(stdout);
 }
 return 0;
}catch(const std::exception&e){std::fprintf(stderr,"ERROR %s\n",e.what());return 1;}
