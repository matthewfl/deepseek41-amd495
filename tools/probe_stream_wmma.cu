// Direct production WMMA resource comparison; no model, dispatch, or defaults change.
#include "ggml-cuda/fattn.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
static void check(hipError_t e){if(e!=hipSuccess){fprintf(stderr,"HIP: %s\n",hipGetErrorString(e));std::abort();}}
static float value(size_t i,unsigned salt){uint32_t x=uint32_t(i)^salt;x^=x>>16;x*=0x7feb352dU;x^=x>>15;return (int(x&65535)-32768)*.000006f;}
template<class T>struct Device{T*p=nullptr;explicit Device(size_t n){check(hipMalloc(&p,n*sizeof(T)));}~Device(){if(p)check(hipFree(p));}void upload(const std::vector<T>&v){check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}};
struct Case{
 int q,history,raw_rows,compressed_rows;Device<float> query,raw,sinks,out;Device<half> compressed;Device<int> map,indices,counts,bounds;
 std::vector<int> host_map,host_indices;
 Case(int width,int h):q(width),history(h),raw_rows(128+q),compressed_rows((h+q)/4+1),query(size_t(q)*64*512),raw(size_t(raw_rows)*512),sinks(64),out(size_t(q)*64*512),compressed(size_t(compressed_rows)*512),map(compressed_rows),indices(size_t(q)*512),counts(q),bounds(size_t(q)*4){
  std::vector<float> f(size_t(q)*64*512);for(size_t i=0;i<f.size();++i)f[i]=value(i,13);query.upload(f);
  f.resize(size_t(raw_rows)*512);for(size_t i=0;i<f.size();++i)f[i]=value(i,29);raw.upload(f);
  f.resize(64);for(int i=0;i<64;++i)f[i]=value(i,31);sinks.upload(f);
  std::vector<half> c(size_t(compressed_rows)*512);for(size_t i=0;i<c.size();++i)c[i]=__float2half(value(i,43));compressed.upload(c);
  host_map.resize(compressed_rows);std::iota(host_map.begin(),host_map.end(),0);std::mt19937 rng(41);std::shuffle(host_map.begin(),host_map.end(),rng);map.upload(host_map);
  host_indices.resize(size_t(q)*512);std::vector<int>b(size_t(q)*4),n(q,512);
  for(int t=0;t<q;++t){b[t*4]=t;b[t*4+1]=t+127;b[t*4+2]=raw_rows;b[t*4+3]=raw_rows+(history+t)/4-1;
   for(int k=0;k<512;++k)host_indices[size_t(t)*512+k]=raw_rows+int((uint64_t(k)*251+uint64_t(t)*17)%((history+t)/4));}
  indices.upload(host_indices);counts.upload(n);bounds.upload(b);
 }
 template<int G,int W>void launch(){ds4_inverse_rope_params rope{};ds4_flash_attn_d512_streaming_wmma_kernel<G,true,true,W,1><<<dim3(q,64/(G*16)),dim3(32,W)>>>(out.p,query.p,512,size_t(q)*512,nullptr,nullptr,sinks.p,q,64,raw_rows+compressed_rows,1.f/std::sqrt(512.f),bounds.p,indices.p,counts.p,512,rope,nullptr,nullptr,raw.p,compressed.p,map.p,raw_rows);check(hipGetLastError());}
 void launch(int variant){if(variant==0)launch<2,16>();else if(variant==1)launch<1,8>();else launch<2,8>();}
 std::vector<float> samples(){std::vector<float>v;for(int t:{0,q/2,q-1})for(int h:{0,17,63}){size_t at=v.size();v.resize(at+512);check(hipMemcpy(v.data()+at,out.p+(size_t(t)*64+h)*512,512*4,hipMemcpyDeviceToHost));}return v;}
 std::vector<float> oracle(){std::vector<float>v;for(int t:{0,q/2,q-1})for(int h:{0,17,63}){
  std::vector<double>s(640),result(512);double maximum=value(h,31),sum=0;
  auto key=[&](int r,int d){if(r<128)return __half2float(__float2half(value(size_t(t+r)*512+d,29)));const int logical=host_indices[size_t(t)*512+r-128]-raw_rows;return __half2float(__float2half(value(size_t(host_map[logical])*512+d,43)));};
  for(int r=0;r<640;++r){double dot=0;for(int d=0;d<512;++d)dot+=double(__half2float(__float2half(value((size_t(h)*q+t)*512+d,13))))*key(r,d);s[r]=dot/std::sqrt(512.);maximum=std::max(maximum,s[r]);}
  sum=std::exp(double(value(h,31))-maximum);for(auto &x:s){x=std::exp(x-maximum);sum+=x;}for(int r=0;r<640;++r)for(int d=0;d<512;++d)result[d]+=s[r]*key(r,d);for(auto x:result)v.push_back(float(x/sum));
 }return v;}
};
static double error(const std::vector<float>&a,const std::vector<float>&b){double e=0,n=0;for(size_t i=0;i<a.size();++i){if(!std::isfinite(a[i])||!std::isfinite(b[i]))std::abort();double d=double(a[i])-b[i];e+=d*d;n+=double(b[i])*b[i];}return e/std::max(n,1e-30);}
int main(int argc,char**argv){bool plan=false;int onlyq=0,onlyh=0,blocks=3,repeats=1;for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--plan")plan=true;else if(a=="--queries"&&i+1<argc)onlyq=std::atoi(argv[++i]);else if(a=="--history"&&i+1<argc)onlyh=std::atoi(argv[++i]);else if(a=="--blocks"&&i+1<argc)blocks=std::atoi(argv[++i]);else if(a=="--repeats"&&i+1<argc)repeats=std::atoi(argv[++i]);else return 2;}
 if(blocks<1||blocks>10||repeats<1||repeats>10)return 2;
 if((onlyq&&onlyq!=4096&&onlyq!=8192)||(onlyh&&onlyh!=16384&&onlyh!=65536&&onlyh!=131072))return 2;
 for(int q:{4096,8192})for(int history:{16384,65536,131072}){if(blocks<1||blocks>10||repeats<1||repeats>10)return 2;
 if((onlyq&&q!=onlyq)||(onlyh&&history!=onlyh))continue;
  printf("plan q=%d history=%d ratio=4 heads=64 dim=512 selected=512 raw=128 variants=2/16,1/8 rejected=2/8-private132B sampled_oracle_tokens=3 heads=3\n",q,history);if(plan)continue;
  Case c(q,history);auto truth=c.oracle();c.launch(0);check(hipDeviceSynchronize());auto baseline=c.samples();double base=error(baseline,truth);if(base>1e-5)std::abort();
  for(int v=0;v<2;++v){c.launch(v);check(hipDeviceSynchronize());auto actual=c.samples();double delta=error(actual,baseline),quality=error(actual,truth);printf("quality q=%d history=%d variant=%d baseline_nmse=%.9g oracle_nmse=%.9g reference_oracle_nmse=%.9g\n",q,history,v,delta,quality,base);if(delta>1e-5||quality>std::max(1e-6,base*4))std::abort();}
  hipEvent_t begin,end;check(hipEventCreate(&begin));check(hipEventCreate(&end));
  // Bounded ABBA pairs with explicit baseline drift.
  for(int candidate:{1})for(int sample=0;sample<blocks;++sample)for(int v:{0,candidate,candidate,0}){c.launch(v);check(hipDeviceSynchronize());check(hipEventRecord(begin));for(int r=0;r<repeats;++r)c.launch(v);check(hipEventRecord(end));check(hipEventSynchronize(end));float ms;check(hipEventElapsedTime(&ms,begin,end));printf("timing q=%d history=%d candidate=%d variant=%d sample=%d event_ms=%.6f iterations=%d\n",q,history,candidate,v,sample,ms/repeats,repeats);fflush(stdout);}
  check(hipEventDestroy(begin));check(hipEventDestroy(end));
 }
}
