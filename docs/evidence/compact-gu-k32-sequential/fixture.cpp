#include <hip/hip_runtime.h>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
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
static double event_ms(const std::function<void()>&fn,int reps=5){hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));fn();CK(hipDeviceSynchronize());std::vector<float> times;for(int i=0;i<reps;i++){CK(hipEventRecord(a));fn();CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));times.push_back(ms);}std::sort(times.begin(),times.end());CK(hipEventDestroy(a));CK(hipEventDestroy(b));return times[times.size()/2];}

int main(int argc,char **argv)try{
 setvbuf(stdout,nullptr,_IONBF,0);
 const int queries=argc>1?std::atoi(argv[1]):128;if(queries!=128&&queries!=341)throw std::runtime_error("q128 or q341 only");

 hipModule_t ref_module,prod_module,baseline_module;CK(hipModuleLoad(&ref_module,"/home/llm-server/.cache/ds41-runs/compact-k32-sequential-host-v1/reference.hsaco"));CK(hipModuleLoad(&prod_module,"/home/llm-server/.cache/ds41-runs/compact-k32-sequential-host-v1/production.hsaco"));
 CK(hipModuleLoad(&baseline_module,"/home/llm-server/.cache/ds41-runs/compact-k32-sequential-host-v1/baseline.hsaco"));
 hipFunction_t decoder,raw_gu,bf_gu,cached_gu,local_gu,gate_gu;
 CK(hipModuleGetFunction(&decoder,ref_module,"_Z14control_decodePKhPtii"));
 CK(hipModuleGetFunction(&raw_gu,ref_module,"_ZN12_GLOBAL__N_121mmb_routed_glu_kernelILi128ELi128ELi32ELi64ELi48ELb1EEEvPKhS2_PKPKvS6_mPKtPfPtbPKiSC_SC_PKjiifS2_"));CK(hipModuleGetFunction(&bf_gu,ref_module,"_ZN12_GLOBAL__N_121mmb_routed_glu_kernelILi128ELi128ELi32ELi64ELi2ELb1EEEvPKhS2_PKPKvS6_mPKtPfPtbPKiSC_SC_PKjiifS2_"));
 CK(hipModuleGetFunction(&cached_gu,baseline_module,"_ZN12_GLOBAL__N_134mmb_iq2_selector_routed_glu_kernelILi128ELi128ELi32ELi64ELi48ELb1EEEvPKhS2_PKPKvS6_mPKtPfPtbPKiSC_SC_PKjiifS2_"));CK(hipModuleGetFunction(&local_gu,prod_module,"_ZN12_GLOBAL__N_122compact_k32_sequentialILb1EEEvPKhmPKtPfPtbPKiS8_S8_PKjiifPKf"));
 CK(hipModuleGetFunction(&gate_gu,prod_module,"_ZN12_GLOBAL__N_122compact_k32_sequentialILb0EEEvPKhmPKtPfPtbPKiS8_S8_PKjiifPKf"));
 auto module_gu=[&](hipFunction_t fn,dim3 grid,const uint8_t*g,const uint8_t*u,const void*const*gp,const void*const*up,size_t eb,const uint16_t*x,float*d,uint16_t*dh,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit,const uint8_t*formats){
  void*args[]={&g,&u,&gp,&up,&eb,&x,&d,&dh,&sf,&src,&dst,&bounds,&desc,&M,&K,&limit,&formats};
  CK(hipModuleLaunchKernel(fn,grid.x,grid.y,grid.z,256,1,1,0,nullptr,args,nullptr));
 };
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
 auto decode=[&]{for(int role=0;role<2;++role){const uint8_t*q=(const uint8_t*)(role?u.p:g.p);uint16_t*dest=(uint16_t*)(role?bu.p:bg.p);int rows=E*M,k=K;void*args[]={&q,&dest,&rows,&k};CK(hipModuleLaunchKernel(decoder,E*M,K/64,1,8,1,1,0,nullptr,args,nullptr));}};decode();CK(hipDeviceSynchronize());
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
 Allocation gate_plane(count*4);
 Allocation base(count*4),cand(count*4),bh(count*2),ch(count*2),reference(count*4),referenceh(count*2),ldsout(count*4),ldsh(count*2);
 bool hidden_only=false;

 std::vector<const void*>gate_ptr(E),up_ptr(E);for(int e=0;e<E;e++){gate_ptr[e]=(const uint8_t*)g.p+size_t(e)*qb;up_ptr[e]=(const uint8_t*)u.p+size_t(e)*qb;}std::vector<uint8_t>formats(E,16);
 Allocation agp(E*8),aup(E*8),af(E);CK(hipMemcpy(agp.p,gate_ptr.data(),E*8,hipMemcpyHostToDevice));CK(hipMemcpy(aup.p,up_ptr.data(),E*8,hipMemcpyHostToDevice));CK(hipMemcpy(af.p,formats.data(),E,hipMemcpyHostToDevice));
 auto launch=[&](int arm,bool bf=false){
  if(arm==2&&!bf){
   const uint16_t*input=(const uint16_t*)x.p;const int32_t*si=(const int32_t*)ds.p,*di=(const int32_t*)dd.p,*bo=(const int32_t*)db.p;const uint32_t*des=(const uint32_t*)de.p;
   int m=M,k=K;float limit=10.f;size_t eb=qb;const float*gp=nullptr;const uint8_t*weight=(const uint8_t*)g.p;float*outg=(float*)gate_plane.p;uint16_t*nohidden=nullptr;bool sf=true;
   void*ga[]={&weight,&eb,&input,&outg,&nohidden,&sf,&si,&di,&bo,&des,&m,&k,&limit,&gp};
   CK(hipModuleLaunchKernel(gate_gu,grid.x,grid.y,grid.z,256,1,1,0,nullptr,ga,nullptr));
   weight=(const uint8_t*)u.p;gp=(const float*)gate_plane.p;float*out=(float*)ldsout.p;uint16_t*hout=(uint16_t*)ldsh.p;sf=!hidden_only;
   void*ua[]={&weight,&eb,&input,&out,&hout,&sf,&si,&di,&bo,&des,&m,&k,&limit,&gp};
   CK(hipModuleLaunchKernel(local_gu,grid.x,grid.y,grid.z,256,1,1,0,nullptr,ua,nullptr));return;
  }
hipFunction_t fn=bf?bf_gu:arm==0?raw_gu:arm==1?cached_gu:local_gu;
  auto gp=arm==0?(const void*const*)nullptr:(const void*const*)agp.p;auto up=arm==0?(const void*const*)nullptr:(const void*const*)aup.p;
  module_gu(fn,grid,(uint8_t*)(bf?bg.p:g.p),(uint8_t*)(bf?bu.p:u.p),gp,up,bf?size_t(M)*K*2:qb,(uint16_t*)x.p,(float*)(bf?reference.p:arm==0?base.p:arm==1?cand.p:ldsout.p),(uint16_t*)(bf?referenceh.p:arm==0?bh.p:arm==1?ch.p:ldsh.p),!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f,arm==0?nullptr:(uint8_t*)af.p);
 };
 printf("MODULE_ROUTED explicit_args17 nonnull_pointer_arrays1 formats16 immutable_device_modules1 baseline_separate_c382_candidate_sequential2launches1\n");
 auto full_equal=[&](void*l,void*r,size_t bytes,const char*label){std::vector<uint8_t>a(bytes),b(bytes);CK(hipMemcpy(a.data(),l,bytes,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),r,bytes,hipMemcpyDeviceToHost));if(a!=b)throw std::runtime_error(label);printf("CHECK %s bytes%zu bitexact1\n",label,bytes);};

 auto hidden_check=[&](const char*phase){full_equal(bh.p,ch.p,count*2,"canonical_vs_cached_selector_full_hidden");full_equal(bh.p,ldsh.p,count*2,"canonical_vs_K32_sequential_full_hidden");full_equal(bh.p,referenceh.p,count*2,"hidden_vs_CPUdecoded_BF16_GEMM");std::vector<uint16_t>v(count);CK(hipMemcpy(v.data(),ch.p,count*2,hipMemcpyDeviceToHost));size_t nz=0;for(uint16_t x:v){if((x&0x7f80)==0x7f80)throw std::runtime_error("hidden NaN/Inf or poison");nz+=(x&0x7fff)!=0;}if(!nz)throw std::runtime_error("zero hidden signal");printf("CHECK hidden_phase%s words%zu finite1 nonzero%zu no_NaN_poison1\n",phase,count,nz);};
 CK(hipMemset(gate_plane.p,0xff,count*4));
 for(void*p:{base.p,cand.p,reference.p,ldsout.p})CK(hipMemset(p,0xff,count*4));
 launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());full_equal(base.p,cand.p,count*4,"canonical_vs_cached_selector_F32_poisoned");full_equal(base.p,ldsout.p,count*4,"canonical_vs_K32_sequential_F32_poisoned");full_equal(base.p,reference.p,count*4,"F32_vs_CPUdecoded_BF16_GEMM_poisoned");
 hidden_only=true;CK(hipMemset(gate_plane.p,0xff,count*4));for(void*p:{bh.p,ch.p,referenceh.p,ldsh.p})CK(hipMemset(p,0xff,count*2));launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());hidden_check("before_timing");
 std::vector<float>actual(count);CK(hipMemcpy(actual.data(),cand.p,count*4,hipMemcpyDeviceToHost));double norm=0,error=0;bool nonzero=false;for(float v:actual){if(!std::isfinite(v))throw std::runtime_error("nonfinite output");nonzero|=v!=0;}
 if(!nonzero)throw std::runtime_error("zero output");
 std::vector<float>rg(K),ru(K),gate_words(count);CK(hipMemcpy(gate_words.data(),gate_plane.p,count*4,hipMemcpyDeviceToHost));for(float v:gate_words)if(!std::isfinite(v))throw std::runtime_error("raw F32 gate unwritten/nonfinite");double gate_error=0,gate_norm=0;
 for(int spot=0;spot<32;spot++){const int e=spot%E,qr=(spot*37)%queries,m=(spot*71)%M,token=selected[e][qr];dequantize_row_iq2_xxs((block_iq2_xxs*)(qg.data()+(size_t(e)*M+m)*qb/M),rg.data(),K);dequantize_row_iq2_xxs((block_iq2_xxs*)(qu.data()+(size_t(e)*M+m)*qb/M),ru.data(),K);double vg=0,vu=0;for(int k=0;k<K;k++){double xv=float(hx[size_t(token)*K+k]);vg+=double(ggml_bf16_to_fp32(ggml_fp32_to_bf16(rg[k])))*xv;vu+=double(ggml_bf16_to_fp32(ggml_fp32_to_bf16(ru[k])))*xv;}double gdiff=gate_words[(size_t(e)*queries+qr)*M+m]-vg;gate_error+=gdiff*gdiff;gate_norm+=vg*vg;vg=std::min(vg,10.0);vu=std::clamp(vu,-10.0,10.0);double expected=vg/(1+std::exp(-vg))*vu;double diff=actual[(size_t(e)*queries+qr)*M+m]-expected;error+=diff*diff;norm+=expected*expected;}
 if(error/std::max(norm,1e-30)>1e-9)throw std::runtime_error("FP64 GU spot reference");printf("CHECK FP64spots32 NMSE%.12g CPUdecoded_words%zu queries%d\n",error/std::max(norm,1e-30),checked,queries);
 if(gate_error/std::max(gate_norm,1e-30)>1e-9)throw std::runtime_error("raw G FP64 spot reference");printf("CHECK RAW_GATE FP64spots32 NMSE%.12g owner_bytes%zu all_finite1\n",gate_error/std::max(gate_norm,1e-30),count*4);
 size_t immutable_index=0;auto immutable=[&](void*ptr,const void*src,size_t bytes){std::vector<uint8_t>got(bytes);CK(hipMemcpy(got.data(),ptr,bytes,hipMemcpyDeviceToHost));if(memcmp(got.data(),src,bytes))throw std::runtime_error("input mutated");uint64_t hash=14695981039346656037ULL;for(uint8_t v:got){hash^=v;hash*=1099511628211ULL;}const char*labels[]={"gate","up","activation","src","dst","bounds","desc"};printf("IMMUTABLE %s bytes%zu fnv1a64%016llx exact1\n",labels[(immutable_index++)%7],bytes,(unsigned long long)hash);};
 auto pointer_immutable=[&](){std::vector<const void*>gp(E),up(E);std::vector<uint8_t>fmt(E);CK(hipMemcpy(gp.data(),agp.p,E*8,hipMemcpyDeviceToHost));CK(hipMemcpy(up.data(),aup.p,E*8,hipMemcpyDeviceToHost));CK(hipMemcpy(fmt.data(),af.p,E,hipMemcpyDeviceToHost));if(gp!=gate_ptr||up!=up_ptr||fmt!=formats)throw std::runtime_error("routed pointer/format mutated");puts("IMMUTABLE_ROUTED pointer_arrays_formats exact1");};
 pointer_immutable(); immutable(g.p,qg.data(),qg.size());immutable(u.p,qu.data(),qu.size());immutable(x.p,hx.data(),hx.size()*2);immutable(ds.p,src.data(),src.size()*4);immutable(dd.p,dst.data(),dst.size()*4);immutable(db.p,bounds.data(),bounds.size()*4);immutable(de.p,desc.data(),desc.size()*4);

 hidden_only=true;
 auto sustained=[&](int arm,double target,const char*phase,int window){hipEvent_t begin,end;CK(hipEventCreate(&begin));CK(hipEventCreate(&end));double elapsed=0;int count=0;printf("BEGIN phase%s arm%d window%d queries%d\n",phase,arm,window,queries);while(elapsed<target){CK(hipEventRecord(begin));launch(arm+1);CK(hipEventRecord(end));CK(hipEventSynchronize(end));float ms;CK(hipEventElapsedTime(&ms,begin,end));elapsed+=ms;count++;}printf("WINDOW phase%s arm%d window%d queries%d launches%d elapsed_ms%.9g mean_ms%.9g hidden_only1\n",phase,arm,window,queries,count,elapsed,elapsed/count);CK(hipEventDestroy(begin));CK(hipEventDestroy(end));};
 if(!std::getenv("DS41_K32_NUMERICAL_ONLY")){sustained(0,3000,"warmup",-1);sustained(1,3000,"warmup",-1);int window=0;for(int round=0;round<2;round++)for(int arm:{0,1,1,0})sustained(arm,1000,"timing",window++);}
 hidden_only=true;CK(hipMemset(gate_plane.p,0xff,count*4));for(void*p:{bh.p,ch.p,referenceh.p,ldsh.p})CK(hipMemset(p,0xff,count*2));launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());

 hidden_check("after_timing");
 hidden_only=false;CK(hipMemset(gate_plane.p,0xff,count*4));for(void*p:{base.p,cand.p,reference.p,ldsout.p})CK(hipMemset(p,0xff,count*4));
 launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());
 full_equal(base.p,cand.p,count*4,"fresh_post_F32_cached");full_equal(base.p,ldsout.p,count*4,"fresh_post_F32_K32");full_equal(base.p,reference.p,count*4,"fresh_post_F32_CPUdecoded_reference");
 std::vector<float> post_f32(count),post_gate(count);CK(hipMemcpy(post_f32.data(),ldsout.p,count*4,hipMemcpyDeviceToHost));CK(hipMemcpy(post_gate.data(),gate_plane.p,count*4,hipMemcpyDeviceToHost));
 if(std::memcmp(post_f32.data(),actual.data(),count*4)||std::memcmp(post_gate.data(),gate_words.data(),count*4))throw std::runtime_error("fresh post F32 or gate differs from FP64-qualified initial values");
 hidden_check("after_fresh_F32");puts("CHECK fresh_post_F32_gate_FP64qualified_exact1");


 pointer_immutable(); immutable(g.p,qg.data(),qg.size());immutable(u.p,qu.data(),qu.size());immutable(x.p,hx.data(),hx.size()*2);immutable(ds.p,src.data(),src.size()*4);immutable(dd.p,dst.data(),dst.size()*4);immutable(db.p,bounds.data(),bounds.size()*4);immutable(de.p,desc.data(),desc.size()*4);printf("PASS canonical/cached/K32sequential IQ2 GU same BM128 BN128 WTM32 WTN64 q%d hiddenBF16 nonzero immutable1\n",queries);return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
