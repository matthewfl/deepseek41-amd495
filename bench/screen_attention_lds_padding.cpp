// Model-free kernel-only diagnostic; generated maintained kernel precedes this.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
static void checked(hipError_t e){if(e!=hipSuccess){std::fprintf(stderr,"HIP %s\n",hipGetErrorString(e));std::abort();}}
template<class T>struct Device{
 T*p=nullptr;size_t n;
 explicit Device(size_t count):n(count){checked(hipMalloc(&p,n*sizeof(T)));}
 ~Device(){if(p)hipFree(p);}
 void set(const std::vector<T>&x){checked(hipMemcpy(p,x.data(),n*sizeof(T),hipMemcpyHostToDevice));}
 std::vector<T> get(){std::vector<T>x(n);checked(hipMemcpy(x.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));return x;}
};
static float random_value(size_t i,unsigned salt){uint32_t x=uint32_t(i)+salt*0x9e3779b9u;x^=x>>16;x*=0x7feb352du;x^=x>>15;return (float(x&65535)/65535.f-.5f)*.5f;}
__global__ void evict_attention(unsigned*p,size_t n){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)p[i]=p[i]*1664525u+1013904223u;}
int main(){
 checked(hipSetDevice(0));
 Device<unsigned> eviction((size_t(64)<<20)/4);checked(hipMemset(eviction.p,0,eviction.n*4));
 const int requested=std::getenv("DS41_ATTENTION_LDS_QUERIES")?std::atoi(std::getenv("DS41_ATTENTION_LDS_QUERIES")):0;
 if(requested&&requested!=512&&requested!=1024&&requested!=2048){std::fprintf(stderr,"unsupported query count\n");return 2;}
 for(int queries:{512,1024,2048})for(int history:{65536,131072}){
  if(requested&&queries!=requested)continue;
  constexpr int D=512,H=64,keep=512;
  int raw=queries+127,nkv=raw+history;
  std::vector<float>q(size_t(queries)*H*D),sinks(H),coeff(size_t(queries)*64);
  std::vector<half>kv(size_t(nkv)*D);
  std::vector<int>bounds(size_t(queries)*4),ids(size_t(queries)*keep),counts(queries,keep);
  for(size_t i=0;i<q.size();++i)q[i]=random_value(i,1);
  for(size_t i=0;i<kv.size();++i)kv[i]=__float2half(random_value(i,2));
  for(int h=0;h<H;++h)sinks[h]=random_value(h,3)*2;
  for(int t=0;t<queries;++t){
   bounds[4*t]=t;bounds[4*t+1]=t+127;bounds[4*t+2]=raw;bounds[4*t+3]=nkv-1;
   // A complete, unique, sorted512-row selection, varying per query.
   std::mt19937 rng(73+t);std::vector<int>chosen;chosen.reserve(keep);
   while(chosen.size()<keep){int r=int(rng()%unsigned(history));if(std::find(chosen.begin(),chosen.end(),r)==chosen.end())chosen.push_back(r);}
   std::sort(chosen.begin(),chosen.end());for(int j=0;j<keep;++j)ids[size_t(t)*keep+j]=raw+chosen[j];
   for(int j=0;j<32;++j){float a=.001f*(t+1)*(j+1);coeff[size_t(t)*64+2*j]=std::cos(a);coeff[size_t(t)*64+2*j+1]=std::sin(a);}
  }
  Device<float>dq(q.size()),ds(H),dc(coeff.size()),out0(q.size()),out8(q.size());
  Device<half>dk(kv.size());Device<int>db(bounds.size()),di(ids.size()),dn(counts.size());
  dq.set(q);ds.set(sinks);dc.set(coeff);dk.set(kv);db.set(bounds);di.set(ids);dn.set(counts);
  bool rope_enabled=true;
  auto run=[&](bool padded){
   ds4_inverse_rope_params rope{};rope.enabled=int(rope_enabled);rope.forward_q_enabled=int(rope_enabled);
   if(padded)ds4_flash_attn_d512_streaming_wmma_kernel<2,true,true,16,1,8>
    <<<dim3(queries,2),dim3(32,16)>>>(out8.p,dq.p,D,size_t(queries)*D,dk.p,nullptr,ds.p,queries,H,nkv,1.f/std::sqrt(float(D)),db.p,di.p,dn.p,keep,rope,dc.p,dc.p);
   else ds4_flash_attn_d512_streaming_wmma_kernel<2,true,true,16,1,0>
    <<<dim3(queries,2),dim3(32,16)>>>(out0.p,dq.p,D,size_t(queries)*D,dk.p,nullptr,ds.p,queries,H,nkv,1.f/std::sqrt(float(D)),db.p,di.p,dn.p,keep,rope,dc.p,dc.p);
   checked(hipGetLastError());
  };
  run(false);run(true);checked(hipDeviceSynchronize());
  const auto ref=out0.get(),actual=out8.get();
  if(std::memcmp(ref.data(),actual.data(),ref.size()*4)){size_t bad=0;while(bad<ref.size()&&ref[bad]==actual[bad])++bad;std::fprintf(stderr,"FAIL q=%d history=%d first=%zu ref=%g actual=%g\n",queries,history,bad,ref[bad],actual[bad]);return 1;}
  for(float x:actual)if(!std::isfinite(x))return 1;
  double ms[2]={};hipEvent_t begin,end;checked(hipEventCreate(&begin));checked(hipEventCreate(&end));
  for(int warm=0;warm<2;++warm){run(false);run(true);}checked(hipDeviceSynchronize());
  for(int rep=0;rep<6;++rep)for(int order=0;order<2;++order){bool padded=bool(order^(rep&1));
   evict_attention<<<1024,256>>>(eviction.p,eviction.n);checked(hipEventRecord(begin));run(padded);checked(hipEventRecord(end));checked(hipEventSynchronize(end));float elapsed;checked(hipEventElapsedTime(&elapsed,begin,end));ms[padded]+=elapsed/6.;}
  checked(hipEventDestroy(begin));checked(hipEventDestroy(end));
  // Also cover empty/partial final16-key stages and the disabled RoPE
  // branches without changing the geometry used for the timings above.
  const int selected_sizes[8]={0,1,7,16,31,127,511,512};
  const int raw_sizes[8]={0,1,7,16,31,64,127,128};
  for(int t=0;t<queries;++t){counts[t]=selected_sizes[t%8];bounds[4*t+1]=t+raw_sizes[t%8]-1;}
  dn.set(counts);db.set(bounds);rope_enabled=false;
  run(false);run(true);checked(hipDeviceSynchronize());
  const auto partial0=out0.get(),partial8=out8.get();
  if(std::memcmp(partial0.data(),partial8.data(),partial0.size()*4))return 1;
  for(float x:partial8)if(!std::isfinite(x))return 1;
  std::printf("ATTENTION_LDS q=%d history=%d heads=64 raw=128 selected=512 pad_halfs=8 bitwise=1 finite=1 partial_tile_exact=1 rope_on_off=1 baseline_ms=%.6f padded_ms=%.6f speedup=%.4f\n",queries,history,ms[0],ms[1],ms[0]/ms[1]);std::fflush(stdout);
 }
}
