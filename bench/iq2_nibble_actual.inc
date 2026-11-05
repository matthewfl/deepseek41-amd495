// Model-free execution control with actual roster/input, baseline GGUF weights.
#include "ggml-quants.h"
#include <hip/hip_bfloat16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#define CK(x) do{auto e=(x);if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}while(0)
struct Allocation{void*p=nullptr;size_t bytes;Allocation(size_t n):bytes(n){CK(hipMalloc(&p,n));}~Allocation(){hipFree(p);}};
template<class T>std::vector<T> readfile(const std::string&path,size_t n){std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||size_t(f.tellg())!=n*sizeof(T))throw std::runtime_error("file size "+path);f.seekg(0);std::vector<T>v(n);f.read((char*)v.data(),n*sizeof(T));if(!f)throw std::runtime_error("read "+path);return v;}
template<class T>void upload(Allocation&d,const std::vector<T>&v){if(d.bytes!=v.size()*sizeof(T))throw std::runtime_error("upload size");CK(hipMemcpy(d.p,v.data(),d.bytes,hipMemcpyHostToDevice));}
void upload_weight(Allocation&d,const std::string&path){std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||size_t(f.tellg())!=d.bytes)throw std::runtime_error("weight size "+path);f.seekg(0);std::vector<char>chunk(8<<20);for(size_t off=0;off<d.bytes;){size_t n=std::min(chunk.size(),d.bytes-off);f.read(chunk.data(),n);if(!f)throw std::runtime_error("weight read");CK(hipMemcpy((char*)d.p+off,chunk.data(),n,hipMemcpyHostToDevice));off+=n;}}
template<int BN,int WTN> __global__ __launch_bounds__(MMB_NT,2) void q2_register_down(const uint8_t*W,size_t eb,const uint16_t*x,float*y,const int*ids,const int*bounds,const uint32_t*desc,int M,int K){
 const uint32_t descriptor=desc[blockIdx.y];if(descriptor==UINT32_MAX)return;int expert=descriptor&65535,tile=descriptor>>16,row0=bounds[expert]+tile*BN,count=bounds[expert+1]-row0,m0=blockIdx.x*128;
 __shared__ __align__(16) uint16_t As[128*MMB_LDS_STRIDE],Bs[BN*MMB_LDS_STRIDE];
 q2_register_tile_gemm<128,BN,32,WTN,32+GGML_TYPE_Q2_K,true>(W+size_t(expert)*eb+size_t(m0)*mmb_row_bytes<32+GGML_TYPE_Q2_K>(K),mmb_row_bytes<32+GGML_TYPE_Q2_K>(K),M-m0,x,K,[&](int n){return n<count?ids[row0+n]:-1;},y,nullptr,true,M,[&](int n){return n<count?ids[row0+n]:-1;},m0,count,As,Bs);
}
static double nibble_time(const std::function<void()>&fn,int reps){hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));fn();CK(hipDeviceSynchronize());CK(hipEventRecord(a));for(int i=0;i<reps;i++)fn();CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));CK(hipEventDestroy(a));CK(hipEventDestroy(b));return ms/reps;}
__global__ __launch_bounds__(MMB_NT,2) void nibble_gu(const NibbleBlock*packed,const uint16_t*x,uint16_t*out,const int*src,const int*dst,const int*bounds,const uint32_t*desc,const int*map){
 uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;int e=d&65535,j=d>>16,r0=bounds[e]+j*128,n=bounds[e+1]-r0,m0=blockIdx.x*128,slot=map[e];
 __shared__ __align__(16) uint16_t ag[128*MMB_LDS_STRIDE],au[128*MMB_LDS_STRIDE],bs[128*MMB_LDS_STRIDE];
 const auto*g=packed+size_t(slot)*2*2304*20+size_t(m0)*20;const auto*u=g+2304*20;
 nibble_tile_gemm_glu<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true,true>((const uint8_t*)g,(const uint8_t*)u,size_t(5120/256)*sizeof(NibbleBlock),2304-m0,x,5120,[&](int c){return c<n?src[r0+c]:-1;},nullptr,out,false,2304,[&](int c){return c<n?dst[r0+c]:-1;},m0,n,ag,au,bs,10.f);
}
static uint32_t cpu_code(uint64_t grid,uint8_t signs){uint32_t q=0;for(int j=0;j<8;j++){unsigned v=grid>>(j*8)&255;if(v!=8&&v!=25&&v!=43)throw std::runtime_error("invalid grid magnitude");q|=((v==8?0:v==25?1:2)|((signs>>j&1)<<2))<<(j*4);}return q;}
static void check_representation(){
 Allocation perm(4096*4);nibble_perm_oracle<<<16,256>>>((uint32_t*)perm.p);std::vector<uint32_t>p(4096);CK(hipMemcpy(p.data(),perm.p,perm.bytes,hipMemcpyDeviceToHost));const int levels[8]={8,25,43,0,-8,-25,-43,0};
 for(int i=0;i<4096;i++)for(int j=0;j<4;j++)if(int8_t(p[i]>>(8*j))!=levels[(i>>(j*3))&7])throw std::runtime_error("independent permute byte oracle");
 // All 256 grids, 128 sign codes and 16 subscales, with diverse F16 bases.
 const size_t blocks=256*128;Allocation a(blocks*sizeof(NibbleSynthetic)),b(blocks*8*2);std::vector<NibbleSynthetic>h(blocks);std::vector<uint16_t>v(blocks*8);
 for(uint16_t scale_bits:{uint16_t(0),uint16_t(0x8000),uint16_t(1),uint16_t(0x0400),uint16_t(0x3555),uint16_t(0xb555),uint16_t(0x7bff)}){
  float base=ggml_fp16_to_fp32(scale_bits);
  for(int sub=0;sub<16;sub++){
   float d=base*(0.5f+sub)*0.25f;
   for(int g=0;g<256;g++)for(int s=0;s<128;s++){auto&z=h[g*128+s];z.code=cpu_code(host_iq2xxs_grid[g],host_ksigns_iq2xs[s]);z.scale=d;}
   upload(a,h);nibble_synthetic_oracle<<<(blocks+255)/256,256>>>((NibbleSynthetic*)a.p,(uint16_t*)b.p,blocks);CK(hipMemcpy(v.data(),b.p,b.bytes,hipMemcpyDeviceToHost));
   for(int g=0;g<256;g++)for(int s=0;s<128;s++)for(int j=0;j<8;j++){float value=d*float(host_iq2xxs_grid[g]>>(j*8)&255)*((host_ksigns_iq2xs[s]>>j&1)?-1.f:1.f);auto expected=ggml_fp32_to_bf16(value).bits;if(v[size_t(g*128+s)*8+j]!=expected)throw std::runtime_error("exhaustive BF16 signed decoder mismatch");}
  }
 }
 printf("CHECK independent_perm4096 exhaustive_grid256_sign128_sub16_scale7 BITEXACT\n");
}
int main(int argc,char**argv)try{
 setbuf(stdout,nullptr);if(argc!=3)throw std::runtime_error("snapshot weight-directory required");std::string snap=argv[1],weights=argv[2];constexpr int T=8192,R=6,E=384,D=5120,I=2304,ROWS=T*R;
 check_representation();
 auto fmt=readfile<uint8_t>(snap+"/formats.u8",E);for(auto f:fmt)if(f!=16)throw std::runtime_error("compact-only snapshot required");
 auto bounds=readfile<int>(snap+"/bounds.i32",E+1),src=readfile<int>(snap+"/ids-src.i32",ROWS),dst=readfile<int>(snap+"/ids-dst.i32",ROWS),ids=readfile<int>(snap+"/ids.i32",ROWS);auto routing=readfile<float>(snap+"/routing.f32",ROWS);auto big=readfile<uint32_t>(snap+"/desc-big.u32",ROWS/128+E+1),small=readfile<uint32_t>(snap+"/desc-small.u32",E*2+1);auto input=readfile<uint16_t>(snap+"/compact-input.bf16",size_t(T)*D);
 big.erase(std::remove(big.begin(),big.end(),UINT32_MAX),big.end());small.erase(std::remove(small.begin(),small.end(),UINT32_MAX),small.end());
 std::vector<int>hot;for(int e=0;e<E;e++)if(bounds[e+1]-bounds[e]>=256)hot.push_back(e);if(hot.size()!=48)throw std::runtime_error("expected actual hot48");
 const size_t gb=ggml_row_size(GGML_TYPE_IQ2_XXS,D)*I,db=ggml_row_size(GGML_TYPE_Q2_K,I)*D,nb=size_t(48)*2*I*(D/256)*sizeof(NibbleBlock);if(nb!=707788800)throw std::runtime_error("owner arithmetic");
 size_t owned=0;auto alloc=[&](size_t n){owned+=n;return Allocation(n);};
 Allocation g=alloc(gb*E),u=alloc(gb*E),down=alloc(db*E),x=alloc(input.size()*2),hidden=alloc(size_t(ROWS)*I*2),routed=alloc(size_t(ROWS)*D*4),shared=alloc(size_t(T)*D*4),output=alloc(shared.bytes),as=alloc(src.size()*4),ad=alloc(dst.size()*4),ab=alloc(bounds.size()*4),ai=alloc(ids.size()*4),ar=alloc(routing.size()*4),af=alloc(fmt.size()),ob=alloc(big.size()*4),os=alloc(small.size()*4),packed=alloc(nb),map=alloc(E*4),hotdev=alloc(48*4),hd=alloc(big.size()*4),fd=alloc(big.size()*4),err=alloc(4);
 printf("OWNERS steady_bytes%zu hot48_new%zu oracle_extra_peak%zu phase13GiB_not_admitted1 baseline_weights_retained1 same_allocations_both_arms1\n",owned,nb,size_t(2)*I*D*2);if(owned+size_t(2)*I*D*2>(size_t(13)<<30))throw std::runtime_error("diagnostic13GiB cap (not production proof)");
 upload_weight(g,weights+"/gate.bin");upload_weight(u,weights+"/up.bin");upload_weight(down,weights+"/down.bin");upload(x,input);upload(as,src);upload(ad,dst);upload(ab,bounds);upload(ai,ids);upload(ar,routing);upload(af,fmt);upload(ob,big);upload(os,small);CK(hipMemset(shared.p,0,shared.bytes));CK(hipMemset(err.p,0,4));
 auto build=[&]{nibble_descriptors<<<2,256>>>((int*)ab.p,(uint32_t*)ob.p,big.size(),(int*)map.p,(int*)hotdev.p,(uint32_t*)hd.p,(uint32_t*)fd.p,(unsigned*)err.p);};
 auto pack=[&]{nibble_pack<<<(size_t(48)*2*I*20*8+255)/256,256>>>((uint8_t*)g.p,(uint8_t*)u.p,gb,(NibbleBlock*)packed.p,(int*)hotdev.p);};
 build();pack();CK(hipDeviceSynchronize());unsigned errors;CK(hipMemcpy(&errors,err.p,4,hipMemcpyDeviceToHost));if(errors)throw std::runtime_error("descriptor owner bounds");std::vector<int>actualhot(48);CK(hipMemcpy(actualhot.data(),hotdev.p,48*4,hipMemcpyDeviceToHost));if(actualhot!=hot)throw std::runtime_error("GPU descriptor roster mismatch");
 // One expert at a time: no full expanded 2.26GB GPU weight owner.
 {size_t blocks=size_t(2)*I*20,words=size_t(2)*I*D;Allocation decoded(blocks*256*2);std::vector<uint16_t>values(words);std::vector<NibbleBlock>repacked(blocks);std::vector<uint8_t>raw(gb);std::vector<float>row(D);std::ifstream gate(weights+"/gate.bin",std::ios::binary),up(weights+"/up.bin",std::ios::binary);
 for(int slot=0;slot<48;slot++){
  auto*ptr=(NibbleBlock*)packed.p+size_t(slot)*blocks;nibble_decode_oracle<<<(blocks*32+255)/256,256>>>(ptr,(uint16_t*)decoded.p,blocks);CK(hipMemcpy(values.data(),decoded.p,decoded.bytes,hipMemcpyDeviceToHost));CK(hipMemcpy(repacked.data(),ptr,blocks*sizeof(NibbleBlock),hipMemcpyDeviceToHost));
  for(int role=0;role<2;role++){auto&file=role?up:gate;file.seekg(size_t(hot[slot])*gb);file.read((char*)raw.data(),gb);if(!file)throw std::runtime_error("actual oracle weight read");
   for(int m=0;m<I;m++){auto*b=(const block_iq2_xxs*)(raw.data()+size_t(m)*1320);dequantize_row_iq2_xxs(b,row.data(),D);for(int k=0;k<D;k++)if(values[(size_t(role)*I+m)*D+k]!=ggml_fp32_to_bf16(row[k]).bits)throw std::runtime_error("actual canonical full BF16 mismatch");
    for(int kb=0;kb<20;kb++)for(int group=0;group<8;group++){const auto*q=b[kb].qs+4*group;uint32_t codes=uint32_t(q[0])|uint32_t(q[1])<<16,aux=uint32_t(q[2])|uint32_t(q[3])<<16;auto&z=repacked[(size_t(role)*I+m)*20+kb];uint16_t d_bits;static_assert(sizeof(b[kb].d)==sizeof(d_bits));memcpy(&d_bits,&b[kb].d,sizeof(d_bits));float scale=ggml_fp16_to_fp32(d_bits)*(0.5f+(aux>>28))*0.25f;if(memcmp(&scale,&z.scale[group],4)){uint32_t expected_bits,actual_bits;memcpy(&expected_bits,&scale,4);memcpy(&actual_bits,&z.scale[group],4);printf("INVERSE_SCALE slot%d expert%d role%d row%d block%d group%d d_bits%04x nibble%u expected%.9g actual%.9g bits%08x/%08x\n",slot,hot[slot],role,m,kb,group,unsigned(d_bits),unsigned(aux>>28),scale,z.scale[group],expected_bits,actual_bits);throw std::runtime_error("inverse scale bits");}for(int il=0;il<4;il++)if(z.codes[group*4+il]!=cpu_code(host_iq2xxs_grid[codes>>(8*il)&255],host_ksigns_iq2xs[aux>>(7*il)&127]))throw std::runtime_error("inverse code bits");}
   }
  }
  printf("ACTUAL_PACK slot%d expert%d all_BF16_words%zu inverse_codes_scale_bits_exact1\n",slot,hot[slot],words);
 }}
 auto gu=[&](bool candidate){
  if(candidate){build();pack();nibble_gu<<<dim3(I/128,big.size()),MMB_NT>>>((NibbleBlock*)packed.p,(uint16_t*)x.p,(uint16_t*)hidden.p,(int*)as.p,(int*)ad.p,(int*)ab.p,(uint32_t*)hd.p,(int*)map.p);}
  mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<dim3(I/128,big.size()),MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,nullptr,nullptr,gb,(uint16_t*)x.p,nullptr,(uint16_t*)hidden.p,false,(int*)as.p,(int*)ad.p,(int*)ab.p,(uint32_t*)(candidate?fd.p:ob.p),I,D,10.f);
  mmb_routed_glu_kernel<64,64,16,32,32+GGML_TYPE_IQ2_XXS,true><<<dim3(I/64,small.size()),MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,nullptr,nullptr,gb,(uint16_t*)x.p,nullptr,(uint16_t*)hidden.p,false,(int*)as.p,(int*)ad.p,(int*)ab.p,(uint32_t*)os.p,I,D,10.f);CK(hipGetLastError());
 };
 auto dn=[&]{q2_register_down<128,64><<<dim3(D/128,big.size()),MMB_NT>>>((uint8_t*)down.p,db,(uint16_t*)hidden.p,(float*)routed.p,(int*)ad.p,(int*)ab.p,(uint32_t*)ob.p,D,I);q2_register_down<64,32><<<dim3(D/128,small.size()),MMB_NT>>>((uint8_t*)down.p,db,(uint16_t*)hidden.p,(float*)routed.p,(int*)ad.p,(int*)ab.p,(uint32_t*)os.p,D,I);};
 auto combine=[&]{ds41_bulk_combine<<<(D*T+255)/256,256>>>((float*)routed.p,(float*)shared.p,(float*)ar.p,(int*)ai.p,(uint8_t*)af.p,(float*)output.p,D,R,T,E);};
 gu(false);dn();combine();CK(hipDeviceSynchronize());std::vector<uint16_t>bh(size_t(ROWS)*I),ch(bh.size());std::vector<float>bo(size_t(T)*D),co(bo.size());CK(hipMemcpy(bh.data(),hidden.p,hidden.bytes,hipMemcpyDeviceToHost));CK(hipMemcpy(bo.data(),output.p,output.bytes,hipMemcpyDeviceToHost));for(auto v:bo)if(!std::isfinite(v))throw std::runtime_error("baseline nonfinite");
 gu(true);dn();combine();CK(hipDeviceSynchronize());CK(hipMemcpy(ch.data(),hidden.p,hidden.bytes,hipMemcpyDeviceToHost));CK(hipMemcpy(co.data(),output.p,output.bytes,hipMemcpyDeviceToHost));if(bh!=ch)throw std::runtime_error("full hidden notbitexact NO_TIMING");if(memcmp(bo.data(),co.data(),output.bytes))throw std::runtime_error("full final notbitexact NO_TIMING");CK(hipMemcpy(&errors,err.p,4,hipMemcpyDeviceToHost));if(errors)throw std::runtime_error("descriptor errors NO_TIMING");printf("CHECK full_hidden%zu full_final%zu BITEXACT Q2_SSA_same_both_arms1 no_gather_BN2561 hot_fallback_disjoint1\n",bh.size(),bo.size());
 auto resource=[&](const void*fn,const char*name){hipFuncAttributes at{};CK(hipFuncGetAttributes(&at,fn));printf("RESOURCE %s regs%d LDS%zu private%zu\n",name,at.numRegs,at.sharedSizeBytes,at.localSizeBytes);};resource((const void*)nibble_gu,"nibble_GU");resource((const void*)mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>,"original_GU");
 // Every candidate invocation pays classification+descriptor writes+entire pack.
 // Pair ABBA; no cached packing or stage subtraction from total measurements.
 for(int round=0;round<4;round++)for(int j=0;j<2;j++){bool c=bool(j^(round&1));printf("TIMING round%d candidate%d GU_including_pack_descriptors_ms%.6f\n",round,int(c),nibble_time([&]{gu(c);},3));printf("TIMING round%d candidate%d full_FFN_ms%.6f\n",round,int(c),nibble_time([&]{gu(c);dn();combine();},3));}
 printf("COMPONENT descriptor_ms%.6f pack_ms%.6f independently_timed_not_subtracted1 pack_read_bytes291962880 pack_write_bytes707788800\n",nibble_time(build,5),nibble_time(pack,5));
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
