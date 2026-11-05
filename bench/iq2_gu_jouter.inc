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

template<int MODE>
__global__ void __launch_bounds__(MMB_NT,2) diagnostic_gu(
 const uint8_t*g,const uint8_t*u,size_t expert_bytes,const uint16_t*x,float*out,
 const int*src,const int*dst,const int*bounds,const uint32_t*desc,int M,int K){
 __shared__ __align__(16) uint16_t ag[128*MMB_LDS_STRIDE],au[128*MMB_LDS_STRIDE],bs[128*MMB_LDS_STRIDE];
 const unsigned d=desc[blockIdx.y];const int e=d&65535,j=d>>16,r0=bounds[e]+j*128,cnt=bounds[e+1]-r0,m0=blockIdx.x*128;
 constexpr int WT=32+GGML_TYPE_IQ2_XXS;const size_t rowbytes=mmb_row_bytes<WT>(K);
 if constexpr(MODE>=3)jouter_tile_gemm_glu<MODE-3,128,128,32,64,WT,true,true>(g+e*expert_bytes+m0*rowbytes,u+e*expert_bytes+m0*rowbytes,rowbytes,M-m0,x,K,
  [&](int i){return i<cnt?src[r0+i]:-1;},out,nullptr,true,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,ag,au,bs,10.f);
 else diagnostic_tile_gemm_glu<MODE,128,128,32,64,WT,true,true>(g+e*expert_bytes+m0*rowbytes,u+e*expert_bytes+m0*rowbytes,rowbytes,M-m0,x,K,
  [&](int i){return i<cnt?src[r0+i]:-1;},out,nullptr,true,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,ag,au,bs,10.f);
}
__global__ void delivery_reference(const uint16_t*g,const uint16_t*u,const uint16_t*x,unsigned long long*out,const int*src,const int*bounds,const uint32_t*desc,int M,int K){
 const int tid=threadIdx.x;const unsigned d=desc[blockIdx.y];const int e=d&65535,j=d>>16,r0=bounds[e]+j*128,m0=blockIdx.x*128;
 for(int ks=0;ks<K/64;++ks){unsigned long long sum=0;
  for(int q=tid;q<3*128*64;q+=MMB_NT){const int mat=q/(128*64),v=q%(128*64),row=v/64,k=ks*64+v%64;
   const uint16_t word=mat==0?g[(size_t(e)*M+m0+row)*K+k]:mat==1?u[(size_t(e)*M+m0+row)*K+k]:x[size_t(src[r0+row])*K+k];sum+=(unsigned long long)word*(q+1);}
  const size_t tile=size_t(blockIdx.y)*gridDim.x+blockIdx.x;out[(tile*(K/64)+ks)*MMB_NT+tid]=sum;
 }
}

int main()try{
 constexpr int E=8,K=5120,M=2304,N=8192;constexpr size_t elements=size_t(E)*M*K;const size_t qb=ggml_row_size(GGML_TYPE_IQ2_XXS,K)*M;
 std::vector<uint8_t> qg(qb*E),qu(qb*E);std::mt19937 rng(495);for(auto*p:{&qg,&qu}){for(auto&v:*p)v=uint8_t(rng());for(int e=0;e<E;e++){auto scale=ggml_fp32_to_fp16(.0005f+(e+48)*.0000005f);for(size_t j=size_t(e)*qb;j<size_t(e+1)*qb;j+=sizeof(block_iq2_xxs))std::memcpy(p->data()+j,&scale,2);}}
 Allocation g(qb*E),u(qb*E),bg(elements*2),bu(elements*2),x(size_t(N)*K*2);CK(hipMemcpy(g.p,qg.data(),qg.size(),hipMemcpyHostToDevice));CK(hipMemcpy(u.p,qu.data(),qu.size(),hipMemcpyHostToDevice));
 std::vector<hip_bfloat16> hx(size_t(N)*K);std::uniform_real_distribution<float> random(-.1f,.1f);for(auto&v:hx)v=hip_bfloat16(random(rng));CK(hipMemcpy(x.p,hx.data(),hx.size()*2,hipMemcpyHostToDevice));
 auto decode=[&]{control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(g.p),static_cast<uint16_t*>(bg.p),E*M,K);control_decode<<<dim3(E*M,K/64),8>>>(static_cast<uint8_t*>(u.p),static_cast<uint16_t*>(bu.p),E*M,K);CK(hipGetLastError());};decode();CK(hipDeviceSynchronize());
 // Every expanded BF16 word is checked against independent CPU row decoding.
 std::vector<uint16_t> words(elements);std::vector<float> row(K);size_t checked=0;
 for(int p=0;p<2;p++){CK(hipMemcpy(words.data(),p?bu.p:bg.p,elements*2,hipMemcpyDeviceToHost));const auto&quant=p?qu:qg;for(int r=0;r<E*M;r++){dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(quant.data()+size_t(r)*qb/M),row.data(),K);for(int k=0;k<K;k++){auto expected=ggml_fp32_to_bf16(row[k]);if(words[size_t(r)*K+k]!=expected.bits)throw std::runtime_error("expanded BF16 word mismatch");checked++;}}}

 std::vector<std::vector<int>> selected(E);
 for(int stream=0;stream<4;++stream)for(int t=0;t<2048;++t)for(int route=0;route<6;++route){int expert=(t*6+route+stream*17)%384;if(expert>=48&&expert<56)selected[expert-48].push_back(stream*2048+t);}
 std::vector<int>bounds{0},src,dst;std::vector<uint32_t>desc;
 for(int e=0;e<E;++e){if(selected[e].size()!=128)throw std::runtime_error("requires uniform128 expert routes");for(int token:selected[e]){src.push_back(token);dst.push_back(dst.size());}bounds.push_back(src.size());desc.push_back(e);}
 Allocation ds(src.size()*4),dd(dst.size()*4),db(bounds.size()*4),de(desc.size()*4);
 CK(hipMemcpy(ds.p,src.data(),src.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(dd.p,dst.data(),dst.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(db.p,bounds.data(),bounds.size()*4,hipMemcpyHostToDevice));CK(hipMemcpy(de.p,desc.data(),desc.size()*4,hipMemcpyHostToDevice));

 auto resources=[&](const void*fn,int mode){hipFuncAttributes attr{};CK(hipFuncGetAttributes(&attr,fn));int blocks=0;CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,MMB_NT,0));printf("RESOURCE mode%d VGPR_reported%d LDS_bytes%zu local_bytes%zu max_active_blocks_per_CU%d\n",mode,attr.numRegs,attr.sharedSizeBytes,attr.localSizeBytes,blocks);};
 resources((const void*)diagnostic_gu<0>,0);resources((const void*)diagnostic_gu<1>,1);resources((const void*)diagnostic_gu<2>,2);resources((const void*)diagnostic_gu<3>,3);resources((const void*)diagnostic_gu<4>,4);
 const dim3 grid(M/128,desc.size());const size_t output_bytes=src.size()*M*4,checksum_words=size_t(grid.x)*grid.y*(K/64)*MMB_NT;
 Allocation candidate_full(output_bytes),candidate_preloaded(output_bytes),out(output_bytes),ref(output_bytes),preload(output_bytes),checks(checksum_words*8),checkref(checksum_words*8);
 auto original=[&](bool bf,const void*wg,const void*wu,const void*input,void*output){if(bf)mmb_routed_glu_kernel<128,128,32,64,2,true><<<grid,MMB_NT>>>((const uint8_t*)wg,(const uint8_t*)wu,nullptr,nullptr,size_t(M)*K*2,(const uint16_t*)input,(float*)output,nullptr,true,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f);
  else mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<grid,MMB_NT>>>((const uint8_t*)wg,(const uint8_t*)wu,nullptr,nullptr,qb,(const uint16_t*)input,(float*)output,nullptr,true,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f);CK(hipGetLastError());};
 auto launch=[&](int mode){if(mode==0)diagnostic_gu<0><<<grid,MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)x.p,(float*)out.p,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K);
  if(mode==1)diagnostic_gu<1><<<grid,MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)x.p,(float*)preload.p,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K);
  if(mode==2)diagnostic_gu<2><<<grid,MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)x.p,(float*)checks.p,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K);
  if(mode==3)diagnostic_gu<3><<<grid,MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)x.p,(float*)candidate_full.p,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K);
  if(mode==4)diagnostic_gu<4><<<grid,MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)x.p,(float*)candidate_preloaded.p,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K);CK(hipGetLastError());};
 std::vector<float>a(output_bytes/4),b(a.size());
 auto equal_output=[&](void*left,void*right,const char*label){CK(hipMemcpy(a.data(),left,output_bytes,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),right,output_bytes,hipMemcpyDeviceToHost));for(float v:a)if(!std::isfinite(v))throw std::runtime_error("nonfinite");if(memcmp(a.data(),b.data(),output_bytes))throw std::runtime_error(label);printf("CHECK %s bitexact1 full_elements%zu\n",label,a.size());};
 original(false,g.p,u.p,x.p,ref.p);launch(0);CK(hipDeviceSynchronize());equal_output(out.p,ref.p,"full_vs_original");launch(3);CK(hipDeviceSynchronize());equal_output(candidate_full.p,out.p,"jouter_full_vs_full_bitexact");
 original(true,bg.p,bu.p,x.p,ref.p);CK(hipDeviceSynchronize());equal_output(out.p,ref.p,"full_vs_independent_BF16");
 // Full ordinary GU on repeated canonical first64 weights/activations is a
 // separate arithmetic reference for repeatedly consuming preloaded LDS.
 auto repeated=[&](const std::vector<uint8_t>&q){auto v=q;for(int row=0;row<E*M;++row){const size_t base=size_t(row)*(qb/M);for(int block=0;block<K/256;++block){auto*to=v.data()+base+block*sizeof(block_iq2_xxs);memcpy(to,q.data()+base,2);for(int j=0;j<4;++j)memcpy(to+2+j*16,q.data()+base+2,16);}}return v;};
 auto rg=repeated(qg),ru=repeated(qu);std::vector<hip_bfloat16>rx=hx;for(int row=0;row<N;++row)for(int k=64;k<K;++k)rx[size_t(row)*K+k]=hx[size_t(row)*K+k%64];
 Allocation dg(rg.size()),du(ru.size()),dx(rx.size()*2);CK(hipMemcpy(dg.p,rg.data(),rg.size(),hipMemcpyHostToDevice));CK(hipMemcpy(du.p,ru.data(),ru.size(),hipMemcpyHostToDevice));CK(hipMemcpy(dx.p,rx.data(),rx.size()*2,hipMemcpyHostToDevice));
 original(false,dg.p,du.p,dx.p,ref.p);launch(1);CK(hipDeviceSynchronize());equal_output(preload.p,ref.p,"preloaded_vs_repeated_first64_original");launch(4);CK(hipDeviceSynchronize());equal_output(candidate_preloaded.p,preload.p,"jouter_preloaded_vs_preloaded_bitexact");
 launch(2);delivery_reference<<<grid,MMB_NT>>>((uint16_t*)bg.p,(uint16_t*)bu.p,(uint16_t*)x.p,(unsigned long long*)checkref.p,(int*)ds.p,(int*)db.p,(uint32_t*)de.p,M,K);CK(hipDeviceSynchronize());
 std::vector<unsigned long long> ca(checksum_words),cb(checksum_words);CK(hipMemcpy(ca.data(),checks.p,ca.size()*8,hipMemcpyDeviceToHost));CK(hipMemcpy(cb.data(),checkref.p,cb.size()*8,hipMemcpyDeviceToHost));if(ca!=cb)throw std::runtime_error("perstage delivery checksum mismatch");
 printf("CHECK perstage_checksum_exact1 words%zu bytes%zu independent_BF16_words%zu BM128 BN128 WTM32 WTN64 K5120 accumulator_pairs8 stages80 WMMA_per_wave5120\n",checksum_words,checksum_words*8,checked);
 std::vector<double>times[5];const int order[4]={0,3,1,4};for(int pass=0;pass<4;++pass)for(int j=0;j<4;++j){int mode=order[(pass+j)%4];times[mode].push_back(event_ms([&]{launch(mode);}));}
 for(int mode:{0,3,1,4}){std::sort(times[mode].begin(),times[mode].end());printf("JOUTER mode%d median_ms%.9g no_runtime_subtraction1 no_model_TPS_claim1\n",mode,times[mode][times[mode].size()/2]);}
 return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
