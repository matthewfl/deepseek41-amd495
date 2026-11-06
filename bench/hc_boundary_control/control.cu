#include "reference.cuh"
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>
#define H(x) do{auto rc=(x);if(rc!=hipSuccess)throw std::runtime_error(hipGetErrorString(rc));}while(0)
#define B(x) do{if((x)!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("hipblas failure");}while(0)
constexpr int D=5120,K=20480,T=2048;
__device__ float rounded(float x){asm volatile("":"+v"(x));return x;}
__global__ __launch_bounds__(1024,1) void fused_boundary(const float*R,const float*block,const float*split,float*next,float*collapse,float*norm,int tokens,int ncols,float eps){
 const int t=blockIdx.x,tid=threadIdx.x;float values[4][5];
 const float*p=split+size_t(t)*24;
#pragma unroll
 for(int i=0;i<5;++i){int d=tid+i*1024;float old[4];
#pragma unroll
  for(int h=0;h<4;++h)old[h]=R[size_t(t)*K+h*D+d];
  float v=block[size_t(t)*D+d];
#pragma unroll
  for(int h=0;h<4;++h){float acc=__fmul_rn(v,p[4+h]);
#pragma unroll
   for(int s=0;s<4;++s)acc=__fmaf_rn(p[8+h+s*4],old[s],acc);
   acc=rounded(acc);values[h][i]=acc;next[size_t(t)*K+h*D+d]=acc;
  }
  {
#pragma clang fp contract(off)
  float v0=__fmul_rn(values[0][i],p[0]),v1=__fmul_rn(values[1][i],p[1]);
  float v2=__fmul_rn(values[2][i],p[2]),v3=__fmul_rn(values[3][i],p[3]);
  // Use the original bare additions under contract(off). HIP's RN add
  // wrapper is defined outside this scope and can otherwise contract.
  collapse[size_t(t)*D+d]=(v0+v2)+(v1+v3);
  }
 }
 float tmp=0;
#pragma unroll
 for(int h=0;h<4;++h)
#pragma unroll
  for(int i=0;i<5;++i)tmp+=values[h][i]*values[h][i];
 __shared__ float sums[32];tmp=block_reduce<block_reduce_method::SUM,1024>(tmp,sums);
 const float mean=tmp/ncols;
 const float scale=rsqrtf(mean+eps);
#pragma unroll
 for(int h=0;h<4;++h)
#pragma unroll
  for(int i=0;i<5;++i)norm[size_t(t)*K+h*D+tid+i*1024]=scale*values[h][i];
}
__global__ void init(float*x,size_t n,int kind){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;unsigned v=unsigned(i)*747796405u+2891336453u+kind*131u;v=((v>>((v>>28)+4))^v)*277803737u;v=(v>>22)^v;float z=(int(v&65535)-32768)/32768.f;x[i]=kind==3?z*.002f:kind==2?(i%24<8?(.6f+z*.2f):(.1f+z*.05f)):z;}
struct Buffer{float*base=nullptr;size_t n;Buffer(size_t count):n(count){H(hipMalloc(&base,(n+64)*4));H(hipMemset(base,0x5a,(n+64)*4));}~Buffer(){if(base)hipFree(base);}float*data(){return base+32;}void guards(){unsigned h[64];H(hipMemcpy(h,base,128,hipMemcpyDeviceToHost));H(hipMemcpy(h+32,base+32+n,128,hipMemcpyDeviceToHost));for(auto x:h)if(x!=0x5a5a5a5a)throw std::runtime_error("canary");}};
static void equal(Buffer&a,Buffer&b,const char*name){std::vector<float>x(a.n),y(b.n),relative;relative.reserve(a.n);H(hipMemcpy(x.data(),a.data(),a.n*4,hipMemcpyDeviceToHost));H(hipMemcpy(y.data(),b.data(),b.n*4,hipMemcpyDeviceToHost));size_t bad=0;double maxabs=0,ss=0,se=0;for(size_t i=0;i<a.n;++i){if(!std::isfinite(x[i])||!std::isfinite(y[i]))throw std::runtime_error("nonfinite");bad+=memcmp(&x[i],&y[i],4)!=0;double diff=double(x[i])-y[i];maxabs=std::max(maxabs,fabs(diff));ss+=double(x[i])*x[i];se+=diff*diff;relative.push_back(fabs(diff)/std::max(fabs(double(x[i])),1e-6));}std::sort(relative.begin(),relative.end());double nmse=se/ss;printf("ORACLE %s elements=%zu mismatches=%zu maxabs=%.9g NMSE=%.9g rel_p50=%.9g rel_p99=%.9g rel_max=%.9g signal=%.9g\n",name,a.n,bad,maxabs,nmse,relative[relative.size()/2],relative[relative.size()*99/100],relative.back(),ss);bool exact=!strcmp(name,"canonicalR")||!strcmp(name,"collapse");if(!ss||(exact&&bad)||(!exact&&(nmse>1e-12||maxabs>2e-5)))throw std::runtime_error("numerical gate");}
static void norm_fp64(Buffer&r,Buffer&a,Buffer&b){double ea=0,eb=0,denom=0;std::vector<float>row(K),na(K),nb(K);for(int t:{0,511,1023,2047}){H(hipMemcpy(row.data(),r.data()+size_t(t)*K,K*4,hipMemcpyDeviceToHost));H(hipMemcpy(na.data(),a.data()+size_t(t)*K,K*4,hipMemcpyDeviceToHost));H(hipMemcpy(nb.data(),b.data()+size_t(t)*K,K*4,hipMemcpyDeviceToHost));double ss=0;for(auto z:row)ss+=double(z)*z;double scale=1/std::sqrt(ss/K+double(float(1e-6f)));for(int i=0;i<K;++i){double ref=double(row[i])*scale;ea+=(na[i]-ref)*(na[i]-ref);eb+=(nb[i]-ref)*(nb[i]-ref);denom+=ref*ref;}}printf("FP64_NORM rows=4 elements=81920 baseline_NMSE=%.9g candidate_NMSE=%.9g\n",ea/denom,eb/denom);}

int main()try{setbuf(stdout,nullptr);hipblasHandle_t handle;B(hipblasCreate(&handle));Buffer R(size_t(K)*T),block(size_t(D)*T),split(size_t(24)*T),weights(size_t(K)*24),base(24);Buffer next[2]={size_t(K)*T,size_t(K)*T},collapse[2]={size_t(D)*T,size_t(D)*T},norm[2]={size_t(K)*T,size_t(K)*T},mix[2]={size_t(24)*T,size_t(24)*T},solved[2]={size_t(24)*T,size_t(24)*T};for(auto pair:{std::pair<Buffer*,int>{&R,0},{&block,1},{&split,2},{&weights,3},{&base,1}})init<<<(pair.first->n+255)/256,256>>>(pair.first->data(),pair.first->n,pair.second);H(hipDeviceSynchronize());hipFuncAttributes at{};H(hipFuncGetAttributes(&at,(void*)fused_boundary));printf("RESOURCE VGPR=%d LDS=%zu private=%zu\n",at.numRegs,at.sharedSizeBytes,at.localSizeBytes);if(at.localSizeBytes)throw std::runtime_error("scratch gate");
 auto run=[&](int mode){if(mode){fused_boundary<<<T,1024>>>(R.data(),block.data(),split.data(),next[1].data(),collapse[1].data(),norm[1].data(),T,K,1e-6f);}else{ds4_hc_post_vec4_kernel<<<dim3(20,T),256>>>(R.data(),block.data(),split.data(),next[0].data(),D,K,D,24,K);ds4_hc_collapse_kernel<<<dim3(20,T),256>>>(next[0].data(),split.data(),collapse[0].data(),D,4,T,K,24,D);rms_norm_f32<1024><<<T,1024,128>>>(next[0].data(),norm[0].data(),K,K,0,0,1e-6f);}float one=1,zero=0;B(hipblasSgemm(handle,HIPBLAS_OP_T,HIPBLAS_OP_N,24,T,K,&one,weights.data(),K,norm[mode].data(),K,&zero,mix[mode].data(),24));ds4_hc_pre_split_kernel_t<4><<<T,256>>>(mix[mode].data(),base.data(),solved[mode].data(),0,20,1.f,1.f,1.f,24,24);H(hipGetLastError());};
 run(0);run(1);H(hipDeviceSynchronize());equal(next[0],next[1],"canonicalR");equal(collapse[0],collapse[1],"collapse");equal(norm[0],norm[1],"normalizedR");equal(mix[0],mix[1],"F32mix");equal(solved[0],solved[1],"split");norm_fp64(next[0],norm[0],norm[1]);for(auto *x:{&R,&block,&split,&weights,&base,&next[0],&next[1],&collapse[0],&collapse[1],&norm[0],&norm[1],&mix[0],&mix[1],&solved[0],&solved[1]})x->guards();
 for(int mode:{0,1,1,0}){for(int j=0;j<3;++j)run(mode);H(hipDeviceSynchronize());hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));H(hipEventRecord(a));for(int j=0;j<11;++j)run(mode);H(hipEventRecord(b));H(hipEventSynchronize(b));float ms;H(hipEventElapsedTime(&ms,a,b));printf("TIMING mode=%d whole_boundary_plus_SGEMM_split_ms=%.6f repeats=11\n",mode,ms/11);H(hipEventDestroy(a));H(hipEventDestroy(b));}B(hipblasDestroy(handle));puts("PASS exact_R_collapse_numerically_qualified_norm_mix_split_and_canaries");}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
