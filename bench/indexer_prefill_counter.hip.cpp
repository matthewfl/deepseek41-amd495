// Diagnostic ONLY: actual production scorer TU, no forked kernel/math.
#include "ggml-cuda/ds4-indexer.cu"
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#define HC(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"HIP:%s\n",hipGetErrorString(e));abort();}}while(0)
__global__ void check_scores(const float*x,int n,int tokens,int start,int ratio,unsigned long long*bad){
 size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=size_t(n)*tokens)return;int t=i/n,c=i%n;bool visible=c<(start+t+1)/ratio;
 if(!isfinite(x[i])||(visible?x[i]<0:x[i]!=-1.e30f))atomicAdd(bad,1ull);
}
__global__ void compare_scores(const float*a,const float*b,size_t n,unsigned long long*bad){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n&&__float_as_uint(a[i])!=__float_as_uint(b[i]))atomicAdd(bad,1ull);}
int main(){setbuf(stdout,nullptr);constexpr int T=2048,H=32,D=128,START=129024;
 int ratio=getenv("DS41_INDEXER_RATIO")?atoi(getenv("DS41_INDEXER_RATIO")):2;if(ratio!=1&&ratio!=2)return 2;int N=131072/ratio;
 std::vector<float>q(size_t(T)*H*D),w(size_t(T)*H);std::vector<half>k(size_t(N)*D);
 auto value=[](size_t i,int seed){uint32_t x=uint32_t(i)*747796405u+uint32_t(seed)*2891336453u;x=((x>>((x>>28)+4))^x)*277803737u;x^=x>>22;return float(int(x%61)-30)/64.f;};
 for(size_t i=0;i<q.size();i++)q[i]=value(i,7);for(size_t i=0;i<k.size();i++)k[i]=__float2half(value(i,11));for(size_t i=0;i<w.size();i++)w[i]=float(i%7+1)/16.f;
 float*dq,*dw,*out;half*dk;unsigned long long*bad;HC(hipMalloc(&dq,q.size()*4));HC(hipMalloc(&dw,w.size()*4));HC(hipMalloc(&dk,k.size()*2));HC(hipMalloc(&out,size_t(T)*N*4));HC(hipMalloc(&bad,8));HC(hipMemcpy(dq,q.data(),q.size()*4,hipMemcpyHostToDevice));HC(hipMemcpy(dw,w.data(),w.size()*4,hipMemcpyHostToDevice));HC(hipMemcpy(dk,k.data(),k.size()*2,hipMemcpyHostToDevice));
 const bool cached=getenv("DS41_INDEXER_CACHE_B")&&atoi(getenv("DS41_INDEXER_CACHE_B"));
 auto launch=[&](bool cb,float*dst){if(cb)ds4_indexer_score_wmma_m32_prefill_kernel<true,true,false><<<dim3(N/128,T/32),256>>>(dst,dq,dw,dk,nullptr,N,T,START,H,ratio,0);else ds4_indexer_score_wmma_m32_prefill_kernel<true,false,false><<<dim3(N/128,T/32),256>>>(dst,dq,dw,dk,nullptr,N,T,START,H,ratio,0);HC(hipGetLastError());};
 auto run=[&]{launch(cached,out);};
 run();HC(hipDeviceSynchronize());HC(hipMemset(bad,0,8));check_scores<<<(size_t(T)*N+255)/256,256>>>(out,N,T,START,ratio,bad);unsigned long long errors;HC(hipMemcpy(&errors,bad,8,hipMemcpyDeviceToHost));assert(!errors);
 double maxabs=0,err=0,power=0;for(int z=0;z<64;z++){int t=z*31%T,c=z==0?N-1:(z*2017)%((START+t+1)/ratio);float actual;HC(hipMemcpy(&actual,out+size_t(t)*N+c,4,hipMemcpyDeviceToHost));double ref=0;
  if(c<(START+t+1)/ratio){for(int h=0;h<H;h++){double dot=0;for(int d=0;d<D;d++)dot+=double(q[(size_t(t)*H+h)*D+d])*double(__half2float(k[size_t(c)*D+d]));ref+=fmax(dot,0.0)*w[size_t(t)*H+h];}double e=actual-ref;maxabs=fmax(maxabs,fabs(e));err+=e*e;power+=ref*ref;}else assert(actual==-1.e30f);
 }assert(maxabs<1.e-5&&err/fmax(power,1.e-30)<1.e-10);printf("ORACLE finite_all1 causal_mask_all1 FP64_spots64 maxabs%.9g nmse%.9g\n",maxabs,err/fmax(power,1.e-30));
 if(getenv("DS41_INDEXER_COMPARE_CACHE")){
  float*other;HC(hipMalloc(&other,size_t(T)*N*4));launch(!cached,other);HC(hipMemset(bad,0,8));compare_scores<<<(size_t(T)*N+255)/256,256>>>(out,other,size_t(T)*N,bad);HC(hipMemcpy(&errors,bad,8,hipMemcpyDeviceToHost));printf("CACHE_COMPARISON words%zu mismatches%llu extra_owner_bytes%zu\n",size_t(T)*N,errors,size_t(T)*N*4);assert(!errors);HC(hipFree(other));
 }
 hipEvent_t a,b;HC(hipEventCreate(&a));HC(hipEventCreate(&b));HC(hipEventRecord(a));for(int i=0;i<3;i++)run();HC(hipEventRecord(b));HC(hipEventSynchronize(b));float ms;HC(hipEventElapsedTime(&ms,a,b));printf("CASE T%d N%d H32 D128 ratio%d start129024 variant<true,%s,false> grid%d,64 workgroup256 ms%.6f owners_bytes%zu synthetic_inputs1 no_model_admission_claim1 PASS\n",T,N,ratio,cached?"true":"false",N/128,ms/3,(q.size()+w.size())*4+k.size()*2+size_t(T)*N*4+8);
 HC(hipFree(dq));HC(hipFree(dw));HC(hipFree(dk));HC(hipFree(out));HC(hipFree(bad));return 0;
}
