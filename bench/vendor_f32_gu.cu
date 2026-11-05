// Private numerical/compute control; no production dispatch changes.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-quants.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>
#define H(x) do{auto z=(x);if(z!=hipSuccess)throw std::runtime_error(hipGetErrorString(z));}while(0)
#define B(x) do{auto z=(x);if(z!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error(#x);}while(0)
struct Mem{void*p;Mem(size_t n){H(hipMalloc(&p,n));}~Mem(){hipFree(p);}};
__device__ uint16_t rndbf(float x){return __bfloat16_as_ushort(__float2bfloat16(x));}
__global__ void decode(const block_iq2_xxs*q,uint16_t*y,const uint64_t*grid,const uint8_t*signs,int blocks){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=blocks*256)return;int b=i/256,g=i%256/32,l=i%32/8,j=i%8;const auto &v=q[b];uint32_t a=uint32_t(v.qs[g*4])|uint32_t(v.qs[g*4+1])<<16,c=uint32_t(v.qs[g*4+2])|uint32_t(v.qs[g*4+3])<<16;float d=__half2float(__ushort_as_half(v.d))*(.5f+(c>>28))*.25f;uint64_t gr=grid[(a>>(l*8))&255];y[i]=rndbf(d*((gr>>(j*8))&255)*(signs[(c>>(7*l))&127]&(1<<j)?-1.f:1.f));}
__global__ void gather(const uint16_t*x,const int*ids,uint16_t*y,int n,int k){int i=blockIdx.x*256+threadIdx.x;if(i<n*k)y[i]=x[size_t(ids[i/k])*k+i%k];}
__global__ void swiglu(const float*g,const float*u,uint16_t*y,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)y[i]=rndbf((fminf(g[i],10.f)/(1.f+expf(-fminf(g[i],10.f))))*fmaxf(fminf(u[i],10.f),-10.f));}
static float f(uint16_t b){uint32_t w=uint32_t(b)<<16;float x;memcpy(&x,&w,4);return x;}
static double ms(const std::function<void()>&fn,int reps=5){hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));std::vector<float>t;fn();H(hipDeviceSynchronize());for(int r=0;r<reps;r++){H(hipEventRecord(a));fn();H(hipEventRecord(b));H(hipEventSynchronize(b));float v;H(hipEventElapsedTime(&v,a,b));t.push_back(v);}hipEventDestroy(a);hipEventDestroy(b);sort(t.begin(),t.end());return t[t.size()/2];}
#ifdef MATCH_COMPACT
extern "C" void vendor_control_compact(const uint8_t*,const uint8_t*,const uint16_t*,float*,uint16_t*,const int*,const int*,const uint32_t*,int,bool);
#endif
int main()try{setbuf(stdout,nullptr);constexpr int M=2304,K=5120,NMAX=1024;const size_t W=size_t(M)*K,blocks=W/256;
 std::mt19937 rng(721);std::vector<block_iq2_xxs>q(2*blocks);for(auto&v:q){v.d=ggml_fp32_to_fp16(.0005f);for(auto&s:v.qs)s=uint16_t(rng());}
 std::vector<uint16_t>w(2*W);std::vector<float>row(K);for(int r=0;r<2*M;r++){dequantize_row_iq2_xxs(q.data()+size_t(r)*K/256,row.data(),K);for(int k=0;k<K;k++)w[size_t(r)*K+k]=ggml_fp32_to_bf16(row[k]).bits;}
 std::vector<uint16_t>x(size_t(NMAX)*K);for(auto&v:x)v=ggml_fp32_to_bf16(float(int(rng()%257)-128)/1024).bits;
 std::vector<int>ids(NMAX);for(int i=0;i<NMAX;i++)ids[i]=(i*37)%NMAX;
 Mem dq(q.size()*66),dw(w.size()*2),dx(x.size()*2),di(ids.size()*4),gx(x.size()*2),dg(2048),ds(128),rg(size_t(M)*NMAX*4),ru(size_t(M)*NMAX*4),lg(size_t(M)*NMAX*4),lu(size_t(M)*NMAX*4),hidden(size_t(M)*NMAX*2),work(256u<<20);
 H(hipMemcpy(dq.p,q.data(),q.size()*66,hipMemcpyHostToDevice));H(hipMemcpy(dx.p,x.data(),x.size()*2,hipMemcpyHostToDevice));H(hipMemcpy(di.p,ids.data(),ids.size()*4,hipMemcpyHostToDevice));H(hipMemcpy(dg.p,iq2xxs_grid,2048,hipMemcpyHostToDevice));H(hipMemcpy(ds.p,ksigns_iq2xs,128,hipMemcpyHostToDevice));
 auto dec=[&]{decode<<<(2*W+255)/256,256>>>((block_iq2_xxs*)dq.p,(uint16_t*)dw.p,(uint64_t*)dg.p,(uint8_t*)ds.p,2*blocks);};dec();std::vector<uint16_t>check(w.size());H(hipMemcpy(check.data(),dw.p,check.size()*2,hipMemcpyDeviceToHost));if(check!=w)throw std::runtime_error("canonical IQ2 decode mismatch");printf("DECODE bitexact_words=%zu expanded_owner=%zu compact_owner=%zu\n",w.size(),w.size()*2,q.size()*66);
 // Explicit saturated inputs qualify canonical DS4 clamp and BF16 edge.
 {float sg[]={100,11,10,0,-1,-100},su[]={100,-11,10,12,-12,-100};uint16_t sh[6];H(hipMemcpy(rg.p,sg,sizeof(sg),hipMemcpyHostToDevice));H(hipMemcpy(ru.p,su,sizeof(su),hipMemcpyHostToDevice));swiglu<<<1,256>>>((float*)rg.p,(float*)ru.p,(uint16_t*)hidden.p,6);H(hipMemcpy(sh,hidden.p,sizeof(sh),hipMemcpyDeviceToHost));for(int j=0;j<6;j++){float g=std::min(sg[j],10.f),u=std::max(std::min(su[j],10.f),-10.f);if(sh[j]!=ggml_fp32_to_bf16((g/(1.f+expf(-g)))*u).bits)throw std::runtime_error("saturated DS4 oracle");}printf("SATURATED_DS4 BF16_bitexact=6\n");}
 hipblasHandle_t blas;B(hipblasCreate(&blas));hipblasLtHandle_t lt;B(hipblasLtCreate(&lt));float alpha=1,beta=0;
 for(int N:{256,512,1024}){size_t O=size_t(M)*N;auto gat=[&]{gather<<<(N*K+255)/256,256>>>((uint16_t*)dx.p,(int*)di.p,(uint16_t*)gx.p,N,K);};gat();
 auto gemm=[&](void*out,int role){B(hipblasGemmEx(blas,HIPBLAS_OP_T,HIPBLAS_OP_N,M,N,K,&alpha,(uint16_t*)dw.p+role*W,HIPBLAS_R_16B,K,gx.p,HIPBLAS_R_16B,K,&beta,out,HIPBLAS_R_32F,M,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
 auto post=[&](void*g,void*u){swiglu<<<(O+255)/256,256>>>((float*)g,(float*)u,(uint16_t*)hidden.p,O);};
 gemm(rg.p,0);gemm(ru.p,1);post(rg.p,ru.p);std::vector<float>ref(2*O);H(hipMemcpy(ref.data(),rg.p,O*4,hipMemcpyDeviceToHost));H(hipMemcpy(ref.data()+O,ru.p,O*4,hipMemcpyDeviceToHost));
 double err=0,den=0,maxabs=0;for(int s=0;s<64;s++){int r=(s*131+7)%M,c=(s*67+3)%N,role=s&1;double dot=0;for(int k=0;k<K;k++)dot+=double(f(w[role*W+size_t(r)*K+k]))*f(x[size_t(ids[c])*K+k]);double d=ref[role*O+size_t(c)*M+r]-dot;err+=d*d;den+=dot*dot;maxabs=std::max(maxabs,fabs(d));}printf("ORACLE N=%d fp64_64_NMSE=%.12g maxabs=%.12g\n",N,err/den,maxabs);if(err/den>1e-9)throw std::runtime_error("FP64 oracle");
 #ifdef MATCH_COMPACT
 Mem maps(N*4),bounds(8),descriptors((N/128)*4),compact_raw(O*4),compact_bf(O*2);std::vector<int> dst(N);for(int i=0;i<N;i++)dst[i]=i;int bb[2]={0,N};std::vector<uint32_t>dd(N/128);for(int i=0;i<N/128;i++)dd[i]=uint32_t(i)<<16;
 // The production kernel uses ids_src for input and ids_dst for output: use gathered input and identity maps so output ordering is identical.
 H(hipMemcpy(maps.p,dst.data(),N*4,hipMemcpyHostToDevice));H(hipMemcpy(bounds.p,bb,8,hipMemcpyHostToDevice));H(hipMemcpy(descriptors.p,dd.data(),dd.size()*4,hipMemcpyHostToDevice));
 auto compact=[&](bool raw){vendor_control_compact((uint8_t*)dq.p,(uint8_t*)dq.p+blocks*66,(uint16_t*)gx.p,(float*)compact_raw.p,(uint16_t*)compact_bf.p,(int*)maps.p,(int*)bounds.p,(uint32_t*)descriptors.p,N,raw);};
 compact(true);std::vector<float>cr(O);H(hipMemcpy(cr.data(),compact_raw.p,O*4,hipMemcpyDeviceToHost));
 compact(false);std::vector<uint16_t>cb(O);H(hipMemcpy(cb.data(),compact_bf.p,O*2,hipMemcpyDeviceToHost));
#endif
 hipblasLtMatmulDesc_t desc;hipblasLtMatrixLayout_t a,b,c;hipblasLtMatmulPreference_t pref;B(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));hipblasOperation_t tr=HIPBLAS_OP_T;B(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr)));B(hipblasLtMatrixLayoutCreate(&a,HIP_R_16BF,K,M,K));B(hipblasLtMatrixLayoutCreate(&b,HIP_R_16BF,K,N,K));B(hipblasLtMatrixLayoutCreate(&c,HIP_R_32F,M,N,M));B(hipblasLtMatmulPreferenceCreate(&pref));size_t cap=256u<<20;B(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));hipblasLtMatmulHeuristicResult_t cand[16];int count=0;auto st=hipblasLtMatmulAlgoGetHeuristic(lt,desc,a,b,c,c,pref,16,cand,&count);printf("SUPPORT N=%d status=%d count=%d output=F32\n",N,int(st),count);
 auto alt=[&](int i,void*out,int role){B(hipblasLtMatmul(lt,desc,&alpha,(uint16_t*)dw.p+role*W,a,gx.p,b,&beta,out,c,out,c,&cand[i].algo,work.p,cand[i].workspaceSize,0));};int best=-1;double bestms=1e30;
 for(int i=0;i<count;i++)if(cand[i].state==HIPBLAS_STATUS_SUCCESS&&cand[i].workspaceSize<=cap){double t=ms([&]{alt(i,lg.p,0);alt(i,lu.p,1);},3);if(t<bestms){bestms=t;best=i;}}
 if(best>=0){alt(best,lg.p,0);alt(best,lu.p,1);std::vector<float>out(2*O);H(hipMemcpy(out.data(),lg.p,O*4,hipMemcpyDeviceToHost));H(hipMemcpy(out.data()+O,lu.p,O*4,hipMemcpyDeviceToHost));double e=0,d=0,m=0;size_t diff=0;for(size_t j=0;j<out.size();j++){if(!std::isfinite(out[j])||!std::isfinite(ref[j]))throw std::runtime_error("nonfinite");double z=out[j]-ref[j];e+=z*z;d+=double(ref[j])*ref[j];m=std::max(m,fabs(z));diff+=memcmp(&out[j],&ref[j],4)!=0;}printf("NUMERIC N=%d best=%d full_F32_NMSE=%.12g maxabs=%.12g differing=%zu count=%zu\n",N,best,e/d,m,diff,out.size());if(e/d>1e-8)throw std::runtime_error("Lt oracle");}
 #ifdef MATCH_COMPACT
 if(best>=0){post(lg.p,lu.p);std::vector<uint16_t>vh(O);H(hipMemcpy(vh.data(),hidden.p,O*2,hipMemcpyDeviceToHost));std::vector<float>vr(2*O);H(hipMemcpy(vr.data(),lg.p,O*4,hipMemcpyDeviceToHost));H(hipMemcpy(vr.data()+O,lu.p,O*4,hipMemcpyDeviceToHost));double er=0,de=0,mx=0;size_t different=0;for(size_t j=0;j<O;j++){if(!std::isfinite(cr[j])||!std::isfinite(f(vh[j])))throw std::runtime_error("hidden nonfinite");double d=f(vh[j])-f(cb[j]);er+=d*d;de+=double(f(cb[j]))*f(cb[j]);mx=std::max(mx,fabs(d));different+=vh[j]!=cb[j];}printf("MATCH_HIDDEN N=%d BF16_NMSE=%.12g maxabs=%.12g differing=%zu elements=%zu\n",N,er/de,mx,different,O);}
 for(int arm:{0,1,1,0}){auto run=[&]{if(arm){dec();gat();alt(best,lg.p,0);alt(best,lu.p,1);post(lg.p,lu.p);}else{gat();compact(false);}};printf("MATCH_TIMING N=%d arm=%s total_ms=%.9g\n",N,arm?"decode_gather_Lt_SwiGLU":"gather_compact_fusedGU",ms(run,9));}
#endif
 for(int arm:{0,1,1,0}){if(arm&&best<0)continue;auto pair=[&]{if(arm){alt(best,lg.p,0);alt(best,lu.p,1);post(lg.p,lu.p);}else{gemm(rg.p,0);gemm(ru.p,1);post(rg.p,ru.p);}};double pairms=ms(pair,7),total=ms([&]{dec();gat();pair();},7);printf("RESULT N=%d arm=%s GU_plus_SwiGLU_ms=%.9g decode_gather_GU_SwiGLU_ms=%.9g useful_TF=%.9g expanded_bytes=%zu F32_outputs=%zu\n",N,arm?"Lt":"rocBLAS",pairms,total,4.*M*N*K/pairms/1e9,w.size()*2,2*O*4);}
 hipblasLtMatmulPreferenceDestroy(pref);hipblasLtMatrixLayoutDestroy(a);hipblasLtMatrixLayoutDestroy(b);hipblasLtMatrixLayoutDestroy(c);hipblasLtMatmulDescDestroy(desc);
 }return 0;}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
