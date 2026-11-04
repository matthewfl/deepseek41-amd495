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
 for(int queries:{512,2048})for(int history:{65536,131072}){
  if(std::getenv("DS41_ATTENTION_ONE_CASE")&&(queries!=2048||history!=131072))continue;
  constexpr int D=512,H=64,keep=512;
  int raw=queries+127,nkv=raw+history;
  std::vector<float>q(size_t(queries)*H*D),sinks(H),coeff(size_t(queries)*64);
  std::vector<half>kv(size_t(nkv)*D);
  std::vector<int>bounds(size_t(queries)*4),ids(size_t(queries)*keep),counts(queries,keep);
  for(size_t i=0;i<q.size();++i)q[i]=random_value(i,1);
  for(size_t i=0;i<kv.size();++i)kv[i]=__float2half(random_value(i,2));
  for(int h=0;h<H;++h)sinks[h]=(h%8==0)?8.f:random_value(h,3)*2;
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
  Device<float> scores(size_t(queries)*H*640),denom(size_t(queries)*H);
  Device<half> probabilities(size_t(queries)*H*640);
  Device<half> packed_q(q.size());
  const bool pack=std::getenv("DS41_ATTENTION_PACK_Q");
  bool rope_enabled=true;
  auto pack_query=[&](){two_pass::pack_q<<<(q.size()/2+255)/256,256>>>(packed_q.p,dq.p,queries,dc.p,rope_enabled);};
  auto run=[&](bool padded){
   ds4_inverse_rope_params rope{};rope.enabled=int(rope_enabled);rope.forward_q_enabled=int(rope_enabled);
   if(padded)ds4_flash_attn_d512_streaming_wmma_kernel<2,true,true,16,1,8>
    <<<dim3(queries,2),dim3(32,16)>>>(out8.p,dq.p,D,size_t(queries)*D,dk.p,nullptr,ds.p,queries,H,nkv,1.f/std::sqrt(float(D)),db.p,di.p,dn.p,keep,rope,dc.p,dc.p);
   else {
    if(pack){pack_query();two_pass::qk<true><<<dim3(40,queries),dim3(32,4)>>>(scores.p,dq.p,dk.p,db.p,di.p,dn.p,queries,nkv,1.f/std::sqrt(float(D)),dc.p,rope_enabled,packed_q.p);}else two_pass::qk<<<dim3(40,queries),dim3(32,4)>>>(scores.p,dq.p,dk.p,db.p,di.p,dn.p,queries,nkv,1.f/std::sqrt(float(D)),dc.p,rope_enabled);
    two_pass::softmax<<<queries*H,256>>>(probabilities.p,denom.p,scores.p,ds.p);
    two_pass::pv<<<queries,dim3(32,16)>>>(out0.p,probabilities.p,denom.p,dk.p,db.p,di.p,dn.p,nkv,dc.p,rope_enabled);
   }
   checked(hipGetLastError());
  };
  run(false);run(true);checked(hipDeviceSynchronize());
  const auto ref=out0.get(),actual=out8.get();
  auto assess=[&](const std::vector<float>&candidate,const std::vector<float>&baseline,const char*label){
   double error=0,power=0,maxabs=0;for(size_t i=0;i<candidate.size();++i){if(!std::isfinite(candidate[i])||!std::isfinite(baseline[i]))std::abort();double d=double(candidate[i])-baseline[i];error+=d*d;power+=double(baseline[i])*baseline[i];maxabs=std::max(maxabs,std::abs(d));}
   std::printf("DIFFERENCE %s nmse=%.9g maxabs=%.9g\n",label,error/std::max(power,1e-30),maxabs);
   // Independent FP64 dot/softmax/PV for32 sampled output coordinates.
   double err[2]={},pow=0,mx[2]={};
   for(int sample=0;sample<32;++sample){int t=(sample*67)%queries,h=(sample*13)%H,d=(sample*37)%D;std::vector<double>weights;std::vector<int>rows;
    int nr=std::max(0,bounds[4*t+1]-bounds[4*t]+1);for(int k=0;k<nr;++k)rows.push_back(bounds[4*t]+k);for(int k=0;k<counts[t];++k)rows.push_back(ids[size_t(t)*keep+k]);
    double maxscore=sinks[h];for(int r:rows){double dot=0;for(int j=0;j<D;j+=2){float q0=q[size_t(h)*queries*D+size_t(t)*D+j],q1=q[size_t(h)*queries*D+size_t(t)*D+j+1];if(rope_enabled&&j>=448){size_t c=size_t(t)*64+j-448;float a=q0,b=q1;q0=a*coeff[c]-b*coeff[c+1];q1=a*coeff[c+1]+b*coeff[c];}dot+=double(__half2float(__float2half_rn(q0)))*__half2float(kv[size_t(r)*D+j])+double(__half2float(__float2half_rn(q1)))*__half2float(kv[size_t(r)*D+j+1]);}weights.push_back(dot*(1.f/std::sqrt(float(D))));maxscore=std::max(maxscore,weights.back());}
    double den=std::exp(double(sinks[h])-maxscore),v0=0,v1=0;int j0=d&~1;
    for(size_t k=0;k<rows.size();++k){double e=std::exp(weights[k]-maxscore);den+=e;v0+=e*__half2float(kv[size_t(rows[k])*D+j0]);v1+=e*__half2float(kv[size_t(rows[k])*D+j0+1]);}v0/=den;v1/=den;double exact=(d&1)?v1:v0;
    if(rope_enabled&&d>=448){size_t c=size_t(t)*64+j0-448;exact=(d&1)?v0*coeff[c+1]+v1*coeff[c]:v0*coeff[c]-v1*coeff[c+1];}
    size_t ix=(size_t(t)*H+h)*D+d;double values[2]={candidate[ix],baseline[ix]};pow+=exact*exact;for(int k=0;k<2;++k){double e=values[k]-exact;err[k]+=e*e;mx[k]=std::max(mx[k],std::abs(e));}
   }
   std::printf("FP64_SAMPLE %s n=32 candidate_nmse=%.9g candidate_maxabs=%.9g padded_nmse=%.9g padded_maxabs=%.9g\n",label,err[0]/std::max(pow,1e-30),mx[0],err[1]/std::max(pow,1e-30),mx[1]);
   if(err[0]/std::max(pow,1e-30)>1e-4 || mx[0]>1e-3){std::fprintf(stderr,"FAIL numerical guard\n");std::abort();}
  };
  assess(ref,actual,"rope_full");
  double ms[2]={};hipEvent_t begin,end;checked(hipEventCreate(&begin));checked(hipEventCreate(&end));
  for(int warm=0;warm<2;++warm){run(false);run(true);}checked(hipDeviceSynchronize());
  for(int rep=0;rep<6;++rep)for(int order=0;order<2;++order){bool padded=bool(order^(rep&1));
   evict_attention<<<1024,256>>>(eviction.p,eviction.n);checked(hipEventRecord(begin));run(padded);checked(hipEventRecord(end));checked(hipEventSynchronize(end));float elapsed;checked(hipEventElapsedTime(&elapsed,begin,end));ms[padded]+=elapsed/6.;}
  checked(hipEventDestroy(begin));checked(hipEventDestroy(end));
  // Attribution only: warm resident inputs, no eviction between stages.
  // This is separate from the paired whole-pipeline measurement above.
  auto stage=[&](int which){
   if(which==0){if(pack){two_pass::qk<true><<<dim3(40,queries),dim3(32,4)>>>(scores.p,dq.p,dk.p,db.p,di.p,dn.p,queries,nkv,1.f/std::sqrt(float(D)),dc.p,rope_enabled,packed_q.p);}else two_pass::qk<<<dim3(40,queries),dim3(32,4)>>>(scores.p,dq.p,dk.p,db.p,di.p,dn.p,queries,nkv,1.f/std::sqrt(float(D)),dc.p,rope_enabled);}
   if(which==3)pack_query();
   if(which==1)two_pass::softmax<<<queries*H,256>>>(probabilities.p,denom.p,scores.p,ds.p);
   if(which==2)two_pass::pv<<<queries,dim3(32,16)>>>(out0.p,probabilities.p,denom.p,dk.p,db.p,di.p,dn.p,nkv,dc.p,rope_enabled);
  };
  checked(hipEventCreate(&begin));checked(hipEventCreate(&end));
  for(int which=0;which<(pack?4:3);++which){stage(which);checked(hipEventRecord(begin));for(int r=0;r<3;++r)stage(which);checked(hipEventRecord(end));checked(hipEventSynchronize(end));float elapsed;checked(hipEventElapsedTime(&elapsed,begin,end));std::printf("STAGE q=%d history=%d stage=%d mean_ms=%.6f\n",queries,history,which,elapsed/3);}
  checked(hipEventDestroy(begin));checked(hipEventDestroy(end));
  // Also cover empty/partial final16-key stages and the disabled RoPE
  // branches without changing the geometry used for the timings above.
  const int selected_sizes[8]={0,1,7,16,31,127,511,512};
  const int raw_sizes[8]={0,1,7,16,31,64,127,128};
  for(int t=0;t<queries;++t){counts[t]=selected_sizes[t%8];bounds[4*t+1]=t+raw_sizes[t%8]-1;}
  dn.set(counts);db.set(bounds);rope_enabled=false;
  run(false);run(true);checked(hipDeviceSynchronize());
  const auto partial0=out0.get(),partial8=out8.get();
  assess(partial0,partial8,"no_rope_partial");
  const size_t scratch=size_t(queries)*H*(640*(sizeof(float)+sizeof(half))+sizeof(float))+(pack?q.size()*sizeof(half):0);
  std::printf("ATTENTION_TWO_PASS q=%d history=%d heads=64 raw=128 selected=512 finite=1 pack_q=%d scratch_bytes=%zu pipeline_ms=%.6f padded_ms=%.6f speedup=%.4f\n",queries,history,int(pack),scratch,ms[0],ms[1],ms[1]/ms[0]);std::fflush(stdout);
 }
}
