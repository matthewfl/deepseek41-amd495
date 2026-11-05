#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <functional>
#include "ggml-quants.h"
#define PCHECK(x) do{auto e=(x);if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}while(0)
struct ProbeBuffer{void*p;ProbeBuffer(size_t n){PCHECK(hipMalloc(&p,n));}~ProbeBuffer(){hipFree(p);}};
__global__ __launch_bounds__(256,2) void baseline_gu_raw(const uint8_t*g,const uint8_t*u,
 const uint16_t*x,const int*ids,float*outg,float*outu,int ncols,int arows){
 __shared__ __align__(16) uint16_t ag[128*72],au[128*72],b[128*72];
 constexpr int K=5120;const size_t expert_bytes=size_t(arows)*(K/256)*sizeof(block_iq2_xxs),e=blockIdx.x;
 reference_tile_gemm_glu<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true,true>(g+e*expert_bytes,u+e*expert_bytes,expert_bytes/arows,arows,x,K,
 [=](int i){return i<ncols?ids[e*ncols+i]:-1;},outg+e*128*arows,reinterpret_cast<uint16_t*>(outu+e*128*arows),true,arows,
 [=](int i){return i<ncols?i:-1;},0,ncols,ag,au,b,10.f);
}
static float probe_event(const std::function<void()>&fn,int reps){hipEvent_t a,b;PCHECK(hipEventCreate(&a));PCHECK(hipEventCreate(&b));PCHECK(hipEventRecord(a));for(int i=0;i<reps;i++)fn();PCHECK(hipEventRecord(b));PCHECK(hipEventSynchronize(b));float ms;PCHECK(hipEventElapsedTime(&ms,a,b));PCHECK(hipEventDestroy(a));PCHECK(hipEventDestroy(b));return ms/reps;}
int main()try{
 setvbuf(stdout,nullptr,_IONBF,0);constexpr int E=256,K=5120,NP=128;std::mt19937 rng(5084);
 for(int tail: {128,97,64}){
 const int M=128,N=tail;const size_t rowbytes=ggml_row_size(GGML_TYPE_IQ2_XXS,K),qbytes=size_t(E)*M*rowbytes,words=size_t(E)*NP*M;
 std::vector<uint8_t> hg(qbytes),hu(qbytes);for(auto*q:{&hg,&hu}){for(auto&v:*q)v=uint8_t(rng());for(size_t i=0;i<qbytes;i+=sizeof(block_iq2_xxs)){const auto h=ggml_fp32_to_fp16(.001f+float(rng()%2001)*.000001f);memcpy(q->data()+i,&h,2);}}
 std::vector<uint16_t> hx(size_t(NP)*K);for(auto&v:hx)v=ggml_fp32_to_bf16((int(rng()%20001)-10000)*.00001f).bits;
 std::vector<int> ids(E*N);for(int e=0;e<E;e++)for(int j=0;j<N;j++)ids[e*N+j]=(j*29+e*17)%NP;
 for(int src:ids)if(src<0||src>=NP||src>=8192)throw std::runtime_error("bounded inputID contract");
 ProbeBuffer g(qbytes),u(qbytes),x(hx.size()*2),dids(ids.size()*4),bg(words*4),bu(words*4),cg(words*4),cu(words*4);
 PCHECK(hipMemcpy(g.p,hg.data(),qbytes,hipMemcpyHostToDevice));PCHECK(hipMemcpy(u.p,hu.data(),qbytes,hipMemcpyHostToDevice));PCHECK(hipMemcpy(x.p,hx.data(),hx.size()*2,hipMemcpyHostToDevice));PCHECK(hipMemcpy(dids.p,ids.data(),ids.size()*4,hipMemcpyHostToDevice));
 for(void*p:{bg.p,bu.p,cg.p,cu.p})PCHECK(hipMemset(p,0,words*4));
 auto base=[&]{baseline_gu_raw<<<E,256>>>((uint8_t*)g.p,(uint8_t*)u.p,(uint16_t*)x.p,(int*)dids.p,(float*)bg.p,(float*)bu.p,N,M);PCHECK(hipGetLastError());};
 auto next=[&]{compact_gu_wave_specialized_probe<<<E,384>>>((uint8_t*)g.p,(uint8_t*)u.p,(uint16_t*)x.p,(int*)dids.p,(float*)cg.p,(float*)cu.p,N,M);PCHECK(hipGetLastError());};
 base();next();PCHECK(hipDeviceSynchronize());
 std::vector<float> bv(words),cv(words);double err2=0,ref2=0,maxabs=0;size_t checked=0;
 for(int role=0;role<2;role++){
 PCHECK(hipMemcpy(bv.data(),role?bu.p:bg.p,words*4,hipMemcpyDeviceToHost));PCHECK(hipMemcpy(cv.data(),role?cu.p:cg.p,words*4,hipMemcpyDeviceToHost));
 size_t bad=0;for(size_t i=0;i<words;i++){if(!std::isfinite(cv[i]))throw std::runtime_error("nonfinite");bad+=memcmp(&bv[i],&cv[i],4)!=0;}printf("CHECK N%d role%d words%zu bit_mismatches%zu\n",N,role,words,bad);if(bad)throw std::runtime_error("full raw GU mismatch");
 std::vector<float>w(K);const auto&q=role?hu:hg;
 for(int spot=0;spot<32;spot++){int e=rng()%E,m=rng()%M,n=rng()%N;dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(q.data()+(size_t(e)*M+m)*rowbytes),w.data(),K);double dot=0;for(int k=0;k<K;k++){const float ww=ggml_bf16_to_fp32(ggml_fp32_to_bf16(w[k]));ggml_bf16_t xb;xb.bits=hx[size_t(ids[e*N+n])*K+k];dot+=double(ww)*ggml_bf16_to_fp32(xb);}double error=double(cv[(size_t(e)*NP+n)*M+m])-dot;err2+=error*error;ref2+=dot*dot;maxabs=std::max(maxabs,std::abs(error));checked++;}
 }
 printf("ORACLE N%d spots%zu FP64_NMSE%.12g maxabs%.12g owner_quant_bytes%zu total_device_bytes%zu\n",N,checked,err2/std::max(ref2,1e-30),maxabs,qbytes*2,qbytes*2+hx.size()*2+ids.size()*4+words*16);
 if(err2/std::max(ref2,1e-30)>1e-10||maxabs>.001)throw std::runtime_error("FP64 error bound");
 if(N!=128)continue;
 for(auto f:{(const void*)baseline_gu_raw,(const void*)compact_gu_wave_specialized_probe}){hipFuncAttributes at{};PCHECK(hipFuncGetAttributes(&at,f));printf("RESOURCE %s reported_regs%d shared%zu local%zu\n",f==(const void*)baseline_gu_raw?"base":"specialized",at.numRegs,at.sharedSizeBytes,at.localSizeBytes);}
 for(int i=0;i<3;i++){base();next();}PCHECK(hipDeviceSynchronize());
 float bm=probe_event(base,3),nm=probe_event(next,3);int reps[2]={std::max(1,int(150/bm)+1),std::max(1,int(150/nm)+1)};
 std::vector<double> times[2];for(int w=0;w<4;w++){int order[2]={w%2?1:0,w%2?0:1};for(int arm:order){float ms=probe_event(arm?std::function<void()>(next):std::function<void()>(base),reps[arm]);times[arm].push_back(ms);printf("WINDOW%d arm%d reps%d per_launch_ms%.9g total_ms%.9g\n",w,arm,reps[arm],ms,ms*reps[arm]);}}
 std::sort(times[0].begin(),times[0].end());std::sort(times[1].begin(),times[1].end());double b=(times[0][1]+times[0][2])/2,n=(times[1][1]+times[1][2])/2;printf("RESULT base_ms%.9g next_ms%.9g speedup%.9g independent_tiles%d weight_owner_bytes%zu rawGU_same_F32_contract1 not_full_FFN_or_TPS1\n",b,n,b/n,E,qbytes*2);
 }
 printf("PASS all rawGU full/tails checks\n");return 0;
}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
