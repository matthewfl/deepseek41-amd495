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
template<int BM,int BN,int WTM,int WTN>
__global__ void __launch_bounds__(MMB_NT,2) sorted_gu(const uint8_t*g,const uint8_t*u,size_t eb,const uint16_t*x,uint16_t*out,const int*src,const int*bounds,const uint32_t*desc,int M,int K){
 const uint32_t d=desc[blockIdx.y];int e=d&65535,j=d>>16,r0=bounds[e]+j*BN,n=bounds[e+1]-r0,m0=blockIdx.x*BM;
 __shared__ __align__(16) uint16_t ag[BM*MMB_LDS_STRIDE],au[BM*MMB_LDS_STRIDE],bs[BN*MMB_LDS_STRIDE];
 constexpr int WT=32+GGML_TYPE_IQ2_XXS;const size_t rb=mmb_row_bytes<WT>(K);
 mmb_tile_gemm_glu<BM,BN,WTM,WTN,WT,true,true>(g+e*eb+size_t(m0)*rb,u+e*eb+size_t(m0)*rb,rb,M-m0,x,K,[&](int i){return i<n?src[r0+i]:-1;},nullptr,out,false,M,[&](int i){return i<n?r0+i:-1;},m0,n,ag,au,bs,10.f);
}
template<int BN,int WTN>
__global__ void __launch_bounds__(MMB_NT,2) sorted_down(const uint8_t*w,size_t eb,const uint16_t*x,float*out,const int*bounds,const uint32_t*desc,int M,int K){
 constexpr int BM=128,WT=32+GGML_TYPE_Q2_K;const uint32_t d=desc[blockIdx.y];int e=d&65535,j=d>>16,r0=bounds[e]+j*BN,n=bounds[e+1]-r0,m0=blockIdx.x*BM;
 __shared__ __align__(16) uint16_t as[BM*MMB_LDS_STRIDE],bs[BN*MMB_LDS_STRIDE];const size_t rb=mmb_row_bytes<WT>(K);
 mmb_tile_gemm<BM,BN,32,WTN,WT,true>(w+e*eb+size_t(m0)*rb,rb,M-m0,x,K,[&](int i){return i<n?r0+i:-1;},out,nullptr,true,M,[&](int i){return i<n?r0+i:-1;},m0,n,as,bs);
}
__global__ void sorted_combine(const float*routed,const float*shared,const float*routing,const int*ids,const uint8_t*formats,const int*inverse,float*out,int dim,int routes,int tokens,int experts){
 const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=dim*tokens)return;const int token=i/dim,column=i%dim;float sum=0;
 for(int route=0;route<routes;route++){int row=token*routes+route,e=ids[row];if(e<0||e>=experts||routing[row]==0)continue;float value=routed[size_t(inverse[row])*dim+column];const float contribution=formats[e]==4?ds41_bulk_bf16(q4x_f2bf(value)):__fmul_rn(value,routing[row]);sum=__fadd_rn(sum,contribution);}out[i]=__fadd_rn(sum,shared[i]);
}
template<ggml_type TYPE>__global__ void spot_decode(const uint8_t*q,uint16_t*out,const int*selected,int K){int s=blockIdx.x,ks=blockIdx.y;const auto*row=q+size_t(selected[s])*mmb_row_bytes<32+TYPE>(K);mmb_decode_slice<TYPE>(row,ks*64,out+size_t(s)*K+ks*64,threadIdx.x);}
__global__ void check_finite_routed(const float*x,size_t n,unsigned*bad){for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)if(!isfinite(x[i]))atomicAdd(bad,1u);}
static double time_ms(const std::function<void()>&fn,int reps){hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));fn();CK(hipDeviceSynchronize());CK(hipEventRecord(a));for(int i=0;i<reps;i++)fn();CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));CK(hipEventDestroy(a));CK(hipEventDestroy(b));return ms/reps;}
int main(int argc,char**argv)try{setbuf(stdout,nullptr);if(argc!=3)throw std::runtime_error("snapshot weight-directory required");std::string snap=argv[1],weights=argv[2];constexpr int T=8192,R=6,E=384,D=5120,I=2304,ROWS=T*R;
 auto fmt=readfile<uint8_t>(snap+"/formats.u8",E);for(auto f:fmt)if(f!=16)throw std::runtime_error("compact-only snapshot required");
 auto bounds=readfile<int>(snap+"/bounds.i32",E+1),src=readfile<int>(snap+"/ids-src.i32",ROWS),dst=readfile<int>(snap+"/ids-dst.i32",ROWS),ids=readfile<int>(snap+"/ids.i32",ROWS);auto routing=readfile<float>(snap+"/routing.f32",ROWS);auto big=readfile<uint32_t>(snap+"/desc-big.u32",ROWS/128+E+1),small=readfile<uint32_t>(snap+"/desc-small.u32",E*2+1);auto input=readfile<uint16_t>(snap+"/compact-input.bf16",size_t(T)*D);
 big.erase(std::remove(big.begin(),big.end(),UINT32_MAX),big.end());small.erase(std::remove(small.begin(),small.end(),UINT32_MAX),small.end());std::vector<int>inverse(ROWS,-1);for(int r=0;r<ROWS;r++){if(dst[r]<0||dst[r]>=ROWS||inverse[dst[r]]!=-1)throw std::runtime_error("invalid inverse permutation");inverse[dst[r]]=r;}for(int r=0;r<ROWS;r++)if(dst[inverse[r]]!=r)throw std::runtime_error("inverse roundtrip");
 const size_t gb=ggml_row_size(GGML_TYPE_IQ2_XXS,D)*I,db=ggml_row_size(GGML_TYPE_Q2_K,I)*D;
 const size_t ownerbytes=2*gb*E+db*E+input.size()*2+size_t(ROWS)*I*2+size_t(ROWS)*D*4+2*size_t(T)*D*4+(src.size()*4*3+routing.size()*4+fmt.size()+bounds.size()*4+inverse.size()*4+(big.size()+small.size())*4);
 if(ownerbytes>(size_t(8)<<30))throw std::runtime_error("8GiB diagnostic owner cap");printf("OWNERS GPU_bytes%zu cap8589934592 diagnostic_not_production1 weights_baseline_GGUF_not_authenticated_versions1\n",ownerbytes);
 Allocation g(gb*E),u(gb*E),down(db*E),x(input.size()*2),hidden(size_t(ROWS)*I*2),routed(size_t(ROWS)*D*4),shared(size_t(T)*D*4),output(shared.bytes),as(src.size()*4),ad(dst.size()*4),ab(bounds.size()*4),ai(ids.size()*4),ar(routing.size()*4),af(fmt.size()),ob(big.size()*4),os(small.size()*4),iv(inverse.size()*4),bad(4);
 upload_weight(g,weights+"/gate.bin");upload_weight(u,weights+"/up.bin");upload_weight(down,weights+"/down.bin");upload(x,input);upload(as,src);upload(ad,dst);upload(ab,bounds);upload(ai,ids);upload(ar,routing);upload(af,fmt);upload(ob,big);upload(os,small);upload(iv,inverse);CK(hipMemset(shared.p,0,shared.bytes));
 // CPUcanonicalF32->BF16 checks for8 actual rows per tensor; no full expansion.
 for(int role=0;role<3;role++){int K=role==2?I:D,M=role==2?D:I;ggml_type type=role==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;size_t rowbytes=ggml_row_size(type,K);std::vector<int>selected;for(int j=0;j<8;j++)selected.push_back(((j*53+29)%E)*M+(j*97)%M);Allocation sel(32),decoded(size_t(8)*K*2);upload(sel,selected);auto*payload=(uint8_t*)(role==0?g.p:role==1?u.p:down.p);if(role==2)spot_decode<GGML_TYPE_Q2_K><<<dim3(8,K/64),8>>>(payload,(uint16_t*)decoded.p,(int*)sel.p,K);else spot_decode<GGML_TYPE_IQ2_XXS><<<dim3(8,K/64),8>>>(payload,(uint16_t*)decoded.p,(int*)sel.p,K);CK(hipDeviceSynchronize());std::vector<uint16_t>actual(8*K);CK(hipMemcpy(actual.data(),decoded.p,actual.size()*2,hipMemcpyDeviceToHost));std::ifstream f(weights+(role==0?"/gate.bin":role==1?"/up.bin":"/down.bin"),std::ios::binary);std::vector<uint8_t>raw(rowbytes);std::vector<float>row(K);for(int j=0;j<8;j++){f.seekg(size_t(selected[j])*rowbytes);f.read((char*)raw.data(),raw.size());if(role==2)dequantize_row_q2_K((const block_q2_K*)raw.data(),row.data(),K);else dequantize_row_iq2_xxs((const block_iq2_xxs*)raw.data(),row.data(),K);for(int k=0;k<K;k++)if(actual[j*K+k]!=ggml_fp32_to_bf16(row[k]).bits)throw std::runtime_error("CPUspotweightdecode mismatch");}printf("CPU_DECODE role%d exact_BF16_words%d\n",role,8*K);}
 auto gu=[&](bool candidate){if(candidate){
 sorted_gu<128,128,32,64><<<dim3(I/128,big.size()),MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,gb,(uint16_t*)x.p,(uint16_t*)hidden.p,(int*)as.p,(int*)ab.p,(uint32_t*)ob.p,I,D);
 sorted_gu<64,64,16,32><<<dim3(I/64,small.size()),MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,gb,(uint16_t*)x.p,(uint16_t*)hidden.p,(int*)as.p,(int*)ab.p,(uint32_t*)os.p,I,D);
 }else{
 mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<dim3(I/128,big.size()),MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,nullptr,nullptr,gb,(uint16_t*)x.p,nullptr,(uint16_t*)hidden.p,false,(int*)as.p,(int*)ad.p,(int*)ab.p,(uint32_t*)ob.p,I,D,10.f);
 mmb_routed_glu_kernel<64,64,16,32,32+GGML_TYPE_IQ2_XXS,true><<<dim3(I/64,small.size()),MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,nullptr,nullptr,gb,(uint16_t*)x.p,nullptr,(uint16_t*)hidden.p,false,(int*)as.p,(int*)ad.p,(int*)ab.p,(uint32_t*)os.p,I,D,10.f);}
 CK(hipGetLastError());};
 auto dn=[&](bool candidate){if(candidate){
 sorted_down<128,64><<<dim3(D/128,big.size()),MMB_NT>>>((uint8_t*)down.p,db,(uint16_t*)hidden.p,(float*)routed.p,(int*)ab.p,(uint32_t*)ob.p,D,I);
 sorted_down<64,32><<<dim3(D/128,small.size()),MMB_NT>>>((uint8_t*)down.p,db,(uint16_t*)hidden.p,(float*)routed.p,(int*)ab.p,(uint32_t*)os.p,D,I);
 }else{
 mmb_routed_kernel<128,128,32,64,32+GGML_TYPE_Q2_K><<<dim3(D/128,big.size()),MMB_NT>>>((uint8_t*)down.p,nullptr,db,(uint16_t*)hidden.p,(float*)routed.p,nullptr,true,(int*)ad.p,(int*)ad.p,(int*)ab.p,(uint32_t*)ob.p,D,I);
 mmb_routed_kernel<128,64,32,32,32+GGML_TYPE_Q2_K><<<dim3(D/128,small.size()),MMB_NT>>>((uint8_t*)down.p,nullptr,db,(uint16_t*)hidden.p,(float*)routed.p,nullptr,true,(int*)ad.p,(int*)ad.p,(int*)ab.p,(uint32_t*)os.p,D,I);}
 CK(hipGetLastError());};
 auto combine=[&](bool candidate){if(candidate)sorted_combine<<<(D*T+255)/256,256>>>((float*)routed.p,(float*)shared.p,(float*)ar.p,(int*)ai.p,(uint8_t*)af.p,(int*)iv.p,(float*)output.p,D,R,T,E);else ds41_bulk_combine<<<(D*T+255)/256,256>>>((float*)routed.p,(float*)shared.p,(float*)ar.p,(int*)ai.p,(uint8_t*)af.p,(float*)output.p,D,R,T,E);CK(hipGetLastError());};
 gu(false);dn(false);combine(false);CK(hipDeviceSynchronize());std::vector<uint16_t>baseline_hidden(size_t(ROWS)*I);std::vector<float>baseline_output(size_t(T)*D);CK(hipMemcpy(baseline_hidden.data(),hidden.p,hidden.bytes,hipMemcpyDeviceToHost));CK(hipMemcpy(baseline_output.data(),output.p,output.bytes,hipMemcpyDeviceToHost));for(float v:baseline_output)if(!std::isfinite(v))throw std::runtime_error("nonfinite baseline output");CK(hipMemset(bad.p,0,4));check_finite_routed<<<1024,256>>>((float*)routed.p,size_t(ROWS)*D,(unsigned*)bad.p);unsigned nb;CK(hipMemcpy(&nb,bad.p,4,hipMemcpyDeviceToHost));if(nb)throw std::runtime_error("nonfinite routed output");
 gu(true);CK(hipDeviceSynchronize());std::vector<uint16_t>candidate_hidden(baseline_hidden.size());CK(hipMemcpy(candidate_hidden.data(),hidden.p,hidden.bytes,hipMemcpyDeviceToHost));for(int r=0;r<ROWS;r++)if(memcmp(candidate_hidden.data()+size_t(r)*I,baseline_hidden.data()+size_t(dst[r])*I,size_t(I)*2))throw std::runtime_error("candidate hidden notbitexact underinverse");dn(true);combine(true);CK(hipDeviceSynchronize());std::vector<float>candidate_output(baseline_output.size());CK(hipMemcpy(candidate_output.data(),output.p,output.bytes,hipMemcpyDeviceToHost));if(memcmp(candidate_output.data(),baseline_output.data(),output.bytes))throw std::runtime_error("candidate final notbitexact");printf("CHECK full_hidden_words%zu full_output_F32%zu BITEXACT sorted_layout1 inverse_map_words%zu\n",baseline_hidden.size(),baseline_output.size(),inverse.size());
 auto resource=[&](const void*fn,const char*name){hipFuncAttributes at{};int active;CK(hipFuncGetAttributes(&at,fn));CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,fn,MMB_NT,0));printf("RESOURCE %s regs%d LDS%zu local%zu active%d\n",name,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,active);};resource((const void*)sorted_gu<128,128,32,64>,"sortedGUbig");resource((const void*)sorted_down<128,64>,"sortedDOWNbig");resource((const void*)mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>,"baselinebig");
 for(int round=0;round<4;round++)for(int j=0;j<2;j++){bool c=bool(j^(round&1));printf("TIMING round%d candidate%d GU_ms%.6f\n",round,int(c),time_ms([&]{gu(c);},4));printf("TIMING round%d candidate%d DOWN_ms%.6f\n",round,int(c),time_ms([&]{dn(c);},4));printf("TIMING round%d candidate%d COMBINE_ms%.6f\n",round,int(c),time_ms([&]{combine(c);},4));printf("TIMING round%d candidate%d whole_routed_FFN_ms%.6f\n",round,int(c),time_ms([&]{gu(c);dn(c);combine(c);},3));}
 return 0;}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
