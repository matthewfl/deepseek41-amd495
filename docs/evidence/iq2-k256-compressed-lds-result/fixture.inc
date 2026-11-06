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

int main(int argc,char **argv)try{
 setvbuf(stdout,nullptr,_IONBF,0);
 const int queries=argc>1?std::atoi(argv[1]):128;if(queries!=128&&queries!=341)throw std::runtime_error("q128 or q341 only");
 constexpr int E=8,K=5120,M=2304,N=8192;constexpr size_t elements=size_t(E)*M*K;const size_t qb=ggml_row_size(GGML_TYPE_IQ2_XXS,K)*M;
 std::vector<uint8_t> qg(qb*E),qu(qb*E);std::mt19937 rng(495);int role=0;size_t transitions[20]={};size_t min_distinct=20;
 for(auto*p:{&qg,&qu}){for(auto&v:*p)v=uint8_t(rng());for(int e=0;e<E;e++)for(int r=0;r<M;r++){
  uint16_t seen[20]={};size_t distinct=0;
  for(int block=0;block<K/256;block++){
   const float d=.00045f+.000001f*(block+2*(r%13)+3*e+7*role);
   const uint16_t bits=ggml_fp32_to_fp16(d);if((bits&0x7c00)==0x7c00||(bits&0x7fff)==0)throw std::runtime_error("nonfinite/zero base-scale");
   bool found=false;for(size_t j=0;j<distinct;j++)found|=seen[j]==bits;if(!found)seen[distinct++]=bits;
   if(block&&bits==ggml_fp32_to_fp16(.00045f+.000001f*(block-1+2*(r%13)+3*e+7*role)))throw std::runtime_error("unchanged block-scale transition");
   transitions[block]++;size_t offset=(size_t(e)*M+r)*size_t(K/256)*sizeof(block_iq2_xxs)+size_t(block)*sizeof(block_iq2_xxs);std::memcpy(p->data()+offset,&bits,2);
  }
  min_distinct=std::min(min_distinct,distinct);if(distinct!=20)throw std::runtime_error("row does not have20 distinct block scales");
 }role++;}
 if(min_distinct!=20)throw std::runtime_error("scale diversity gate");for(int block=0;block<20;block++){if(transitions[block]!=size_t(2)*E*M)throw std::runtime_error("block transition coverage");printf("SCALE_STATE block%d rows%zu initial_or_changed1 min_distinct20 role_expert_row_block_varying1\n",block,transitions[block]);}

 Allocation g(qb*E),u(qb*E),bg(elements*2),bu(elements*2),x(size_t(N)*K*2);CK(hipMemcpy(g.p,qg.data(),qg.size(),hipMemcpyHostToDevice));CK(hipMemcpy(u.p,qu.data(),qu.size(),hipMemcpyHostToDevice));
 std::vector<hip_bfloat16> hx(size_t(N)*K);std::uniform_real_distribution<float> random(-.1f,.1f);for(auto&v:hx)v=hip_bfloat16(random(rng));CK(hipMemcpy(x.p,hx.data(),hx.size()*2,hipMemcpyHostToDevice));
 auto decode=[&]{control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(g.p),static_cast<uint16_t*>(bg.p),E*M,K);control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(u.p),static_cast<uint16_t*>(bu.p),E*M,K);CK(hipGetLastError());};decode();CK(hipDeviceSynchronize());
 // Every expanded BF16 word is checked against independent CPU row decoding.
 std::vector<uint16_t> words(elements);std::vector<float> row(K);size_t checked=0;
 for(int p=0;p<2;p++){CK(hipMemcpy(words.data(),p?bu.p:bg.p,elements*2,hipMemcpyDeviceToHost));const auto&quant=p?qu:qg;for(int r=0;r<E*M;r++){dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(quant.data()+size_t(r)*qb/M),row.data(),K);for(int k=0;k<K;k++){auto expected=ggml_fp32_to_bf16(row[k]);if(words[size_t(r)*K+k]!=expected.bits)throw std::runtime_error("expanded BF16 word mismatch");checked++;}}}

 std::vector<std::vector<int>> selected(E);
 for(int stream=0;stream<4;++stream)for(int t=0;t<2048;++t)for(int route=0;route<6;++route){int expert=(t*6+route+stream*17)%384;if(expert>=48&&expert<56)selected[expert-48].push_back(stream*2048+t);}
 for(int e=0;e<E;e++){selected[e].clear();for(int n=0;n<queries;n++)selected[e].push_back((e*997+n*17)%N);}
 std::vector<int>bounds{0},src,dst;std::vector<uint32_t>desc;
 for(int e=0;e<E;++e){for(int token:selected[e]){src.push_back(token);dst.push_back(dst.size());}bounds.push_back(src.size());for(int jt=0;jt<(queries+127)/128;jt++)desc.push_back(e|(jt<<16));}
 Allocation ds(src.size()*4),dd(dst.size()*4),db(bounds.size()*4),de(desc.size()*4);
 CK(hipMemcpy(ds.p,src.data(),src.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(dd.p,dst.data(),dst.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(db.p,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(de.p,desc.data(),desc.size()*4,hipMemcpyHostToDevice));


 const dim3 grid(M/128,desc.size());const size_t count=src.size()*M;
 Allocation base(count*4),cand(count*4),bh(count*2),ch(count*2),reference(count*4),referenceh(count*2),ldsout(count*4),ldsh(count*2);
 bool hidden_only=false;
 auto launch=[&](int arm,bool bf=false){
  if(arm==0){if(bf)mmb_routed_glu_kernel<128,128,32,64,2,true><<<grid,256>>>((uint8_t*)bg.p,(uint8_t*)bu.p,nullptr,nullptr,size_t(M)*K*2,(uint16_t*)x.p,(float*)reference.p,(uint16_t*)referenceh.p,!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f);
   else mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<grid,256>>>((uint8_t*)g.p,(uint8_t*)u.p,nullptr,nullptr,qb,(uint16_t*)x.p,(float*)base.p,(uint16_t*)bh.p,!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f);CK(hipGetLastError());}
  else if(arm==1) CK(ds41_selector_scale_reuse_launch((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)x.p,(float*)cand.p,(uint16_t*)ch.p,!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,desc.size(),10.f));
  else CK(ds41_iq2_k256_lds_launch((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)x.p,(float*)ldsout.p,(uint16_t*)ldsh.p,!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,desc.size(),10.f));
 };
 for(int arm=0;arm<3;arm++){hipFuncAttributes at{};const void*fn=arm==2?ds41_iq2_k256_lds_function():arm==1?ds41_selector_scale_reuse_function():(const void*)mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>;CK(hipFuncGetAttributes(&at,fn));printf("RESOURCE arm%d threads%d registers%d LDS%zu private%zu\n",arm,256,at.numRegs,at.sharedSizeBytes,at.localSizeBytes);}
 auto full_equal=[&](void*l,void*r,size_t bytes,const char*label){std::vector<uint8_t>a(bytes),b(bytes);CK(hipMemcpy(a.data(),l,bytes,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),r,bytes,hipMemcpyDeviceToHost));if(a!=b)throw std::runtime_error(label);printf("CHECK %s bytes%zu bitexact1\n",label,bytes);};

 auto hidden_check=[&](const char*phase){full_equal(bh.p,ch.p,count*2,"canonical_vs_selector_full_hidden");full_equal(bh.p,ldsh.p,count*2,"canonical_vs_rawK256_selector_full_hidden");full_equal(bh.p,referenceh.p,count*2,"hidden_vs_CPUdecoded_BF16_GEMM");std::vector<uint16_t>v(count);CK(hipMemcpy(v.data(),ch.p,count*2,hipMemcpyDeviceToHost));size_t nz=0;for(uint16_t x:v){if((x&0x7f80)==0x7f80)throw std::runtime_error("hidden NaN/Inf or poison");nz+=(x&0x7fff)!=0;}if(!nz)throw std::runtime_error("zero hidden signal");printf("CHECK hidden_phase%s words%zu finite1 nonzero%zu no_NaN_poison1\n",phase,count,nz);};
 for(void*p:{base.p,cand.p,reference.p,ldsout.p})CK(hipMemset(p,0xff,count*4));
 launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());full_equal(base.p,cand.p,count*4,"canonical_vs_selector_F32_poisoned");full_equal(base.p,ldsout.p,count*4,"canonical_vs_rawK256_selector_F32_poisoned");full_equal(base.p,reference.p,count*4,"F32_vs_CPUdecoded_BF16_GEMM_poisoned");
 hidden_only=true;for(void*p:{bh.p,ch.p,referenceh.p,ldsh.p})CK(hipMemset(p,0xff,count*2));launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());hidden_check("before_timing");
 std::vector<float>actual(count);CK(hipMemcpy(actual.data(),cand.p,count*4,hipMemcpyDeviceToHost));double norm=0,error=0;bool nonzero=false;for(float v:actual){if(!std::isfinite(v))throw std::runtime_error("nonfinite output");nonzero|=v!=0;}
 if(!nonzero)throw std::runtime_error("zero output");
 std::vector<float>rg(K),ru(K);
 for(int spot=0;spot<32;spot++){const int e=spot%E,qr=(spot*37)%queries,m=(spot*71)%M,token=selected[e][qr];dequantize_row_iq2_xxs((block_iq2_xxs*)(qg.data()+(size_t(e)*M+m)*qb/M),rg.data(),K);dequantize_row_iq2_xxs((block_iq2_xxs*)(qu.data()+(size_t(e)*M+m)*qb/M),ru.data(),K);double vg=0,vu=0;for(int k=0;k<K;k++){double xv=float(hx[size_t(token)*K+k]);vg+=double(ggml_bf16_to_fp32(ggml_fp32_to_bf16(rg[k])))*xv;vu+=double(ggml_bf16_to_fp32(ggml_fp32_to_bf16(ru[k])))*xv;}vg=std::min(vg,10.0);vu=std::clamp(vu,-10.0,10.0);double expected=vg/(1+std::exp(-vg))*vu;double diff=actual[(size_t(e)*queries+qr)*M+m]-expected;error+=diff*diff;norm+=expected*expected;}
 if(error/std::max(norm,1e-30)>1e-9)throw std::runtime_error("FP64 GU spot reference");printf("CHECK FP64spots32 NMSE%.12g CPUdecoded_words%zu queries%d\n",error/std::max(norm,1e-30),checked,queries);
 size_t immutable_index=0;auto immutable=[&](void*ptr,const void*src,size_t bytes){std::vector<uint8_t>got(bytes);CK(hipMemcpy(got.data(),ptr,bytes,hipMemcpyDeviceToHost));if(memcmp(got.data(),src,bytes))throw std::runtime_error("input mutated");uint64_t hash=14695981039346656037ULL;for(uint8_t v:got){hash^=v;hash*=1099511628211ULL;}const char*labels[]={"gate","up","activation","src","dst","bounds","desc"};printf("IMMUTABLE %s bytes%zu fnv1a64%016llx exact1\n",labels[(immutable_index++)%7],bytes,(unsigned long long)hash);};
 immutable(g.p,qg.data(),qg.size());immutable(u.p,qu.data(),qu.size());immutable(x.p,hx.data(),hx.size()*2);immutable(ds.p,src.data(),src.size()*4);immutable(dd.p,dst.data(),dst.size()*4);immutable(db.p,bounds.data(),bounds.size()*4);immutable(de.p,desc.data(),desc.size()*4);

 hidden_only=true;
 auto sustained=[&](int arm,double target,const char*phase,int window){hipEvent_t begin,end;CK(hipEventCreate(&begin));CK(hipEventCreate(&end));double elapsed=0;int count=0;printf("BEGIN phase%s arm%d window%d queries%d\n",phase,arm,window,queries);while(elapsed<target){CK(hipEventRecord(begin));launch(arm+1);CK(hipEventRecord(end));CK(hipEventSynchronize(end));float ms;CK(hipEventElapsedTime(&ms,begin,end));elapsed+=ms;count++;}printf("WINDOW phase%s arm%d window%d queries%d launches%d elapsed_ms%.9g mean_ms%.9g hidden_only1\n",phase,arm,window,queries,count,elapsed,elapsed/count);CK(hipEventDestroy(begin));CK(hipEventDestroy(end));};
 sustained(0,3000,"warmup",-1);sustained(1,3000,"warmup",-1);int window=0;for(int round=0;round<2;round++)for(int arm:{0,1,1,0})sustained(arm,1000,"timing",window++);
 hidden_only=true;for(void*p:{bh.p,ch.p,referenceh.p,ldsh.p})CK(hipMemset(p,0xff,count*2));
 launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());
 hidden_check("after_timing");

 immutable(g.p,qg.data(),qg.size());immutable(u.p,qu.data(),qu.size());immutable(x.p,hx.data(),hx.size()*2);immutable(ds.p,src.data(),src.size()*4);immutable(dd.p,dst.data(),dst.size()*4);immutable(db.p,bounds.data(),bounds.size()*4);immutable(de.p,desc.data(),desc.size()*4);printf("PASS canonical/cachedscale/rawK256 IQ2 GU same BM128 BN128 WTM32 WTN64 q%d hiddenBF16 nonzero immutable1\n",queries);return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
