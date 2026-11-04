// Private diagnostic; explicit --fixed-three required. No production opt-in.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_grouped_ffn.cuh"
namespace fixed_three = ds41_grouped_ffn;
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#define CK(call) do {auto e=(call);if(e!=hipSuccess){fprintf(stderr,"line%d %s\n",__LINE__,hipGetErrorString(e));std::abort();}}while(0)
constexpr int D=5120,H=2304,Q=12,R=6,N=72;
template<class T>T*alloc(size_t n){T*p;CK(hipMalloc(&p,n*sizeof(T)));return p;}
template<class T>T*upload(const std::vector<T>&v){auto*p=alloc<T>(v.size());CK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));return p;}
int main(int argc,char **argv){
 if(argc!=2||strcmp(argv[1],"--fixed-three")){fprintf(stderr,"Private opt-in: --fixed-three; coordinate GPU window and use shared flock.\n");return 2;}
 std::mt19937 rng(14071);std::vector<float>input(N*D),routing(N);
 for(int t=0;t<Q;++t){for(int d=0;d<D;++d)input[t*R*D+d]=(int(rng()%20001)-10000)*.0001f;for(int r=0;r<R;++r){routing[t*R+r]=(r==0&&t%3==1)?0.f:float(r+1)/21;if(r)std::copy_n(input.data()+t*R*D,D,input.data()+(t*R+r)*D);}}
 std::vector<int>ids(N);for(int t=0;t<Q;++t)for(int r=0;r<R;++r)ids[t*R+r]=t/3*R+r;
 auto*dx=upload(input),*dr=upload(routing);auto*di=upload(ids);auto*dy=alloc<float>(N*D);
 const auto bytes=ds41_mixed::wide_workspace_bytes(D,H,N);auto*workspace=alloc<uint8_t>(bytes+256);auto ws=ds41_mixed::wide_workspace_from_buffer(workspace,D,H,N);CK(hipMemset(workspace+bytes,0x5a,256));
 for(int scenario=0;scenario<9;++scenario){
  const int kind=scenario<5?0:scenario==5?1:scenario==6?1:scenario==7?2:3;
  const int widthcase=scenario<5?scenario:scenario==5?0:4;
  int widths[4]={2+(widthcase>0),2+(widthcase>1),2+(widthcase>2),2+(widthcase>3)};
  const int Q=widths[0]+widths[1]+widths[2]+widths[3],N=Q*R; // compact24x3, mixed24x3, mixed counts1/2/3, native24x3
  const int active=kind==2?48:24,E=384;
  for(int t=0;t<Q;++t)for(int r=0;r<R;++r){int stream=0,local=t;while(local>=widths[stream])local-=widths[stream++];
   ids[t*R+r]=kind!=2?stream*R+r:r<2?stream*12+r:r<4?(local<2?stream*12+r:stream*12+4+r-2):stream*12+6+local*2+r-4;
  }
  CK(hipMemcpy(di,ids.data(),N*4,hipMemcpyHostToDevice));
  auto *triples=alloc<fixed_three::Triple>(N/2);auto *fallback=alloc<int>(N);
  std::vector<void*>owners;std::vector<uint64_t>pointers(6*E);std::vector<uint8_t>formats(E,16);size_t payload=0;
  for(int e=0;e<active;++e){const bool native=kind==3||(kind==1&&e%12==0)||(kind==2&&e%24==0);formats[e]=native?4:16;
   for(int p=0;p<(native?6:3);++p){const size_t size=p>=3?size_t(D)*H/32:native?size_t(D)*H/2:size_t(D)*H/256*(p==2?84:66);payload+=size;std::vector<uint8_t>v(size);
    for(auto&b:v)b=p>=3?121:uint8_t(rng());
    if(!native){auto scale=__float2half(.002f);int stride=p==2?84:66;for(size_t at=0;at<size;at+=stride){memcpy(v.data()+at+(p==2?80:0),&scale,2);if(p==2)memcpy(v.data()+at+82,&scale,2);}}
    auto*device=upload(v);pointers[p*E+e]=uint64_t(device);owners.push_back(device);
   }
  }
  auto*dp=upload(pointers);auto*df=upload(formats);
  auto run=[&](bool use_fixed_three){if(use_fixed_three)CK(fixed_three::launch(dp,df,di,dx,dr,dy,ws,triples,fallback,D,H,N,E,10,0));else CK(ds41_mixed::launch_batched_wide(dp,df,di,dx,dr,dy,ws,D,H,N,E,D,10,0));};
  std::vector<int> hist(E);for(int slot=0;slot<N;++slot)++hist[ids[slot]];int c1=0,c2=0,c3=0;for(int count:hist){c1+=count==1;c2+=count==2;c3+=count==3;}
  printf("HIST scenario=%d q=%d widths=%d%d%d%d kind=%d experts=%d count1=%d count2=%d count3=%d\n",scenario,Q,widths[0],widths[1],widths[2],widths[3],kind,E,c1,c2,c3);fflush(stdout);
  auto check_ownership=[&]{
   std::vector<fixed_three::Triple> descriptor(N/2);std::vector<int> fall(N),owners(N);
   CK(hipMemcpy(descriptor.data(),triples,descriptor.size()*sizeof(descriptor[0]),hipMemcpyDeviceToHost));CK(hipMemcpy(fall.data(),fallback,N*4,hipMemcpyDeviceToHost));
   for(int slot=0;slot<N;++slot)if(ids[slot]>=0&&formats[ids[slot]]==16&&fall[slot]>=0)++owners[slot];
   for(const auto &group:descriptor)if(group.expert>=0){int e=group.expert;assert(e<E&&(hist[e]==2||hist[e]==3)&&formats[e]==16);assert(group.count==hist[e]);for(int c=0;c<group.count;++c){int slot=group.slot[c];assert(slot>=0&&slot<N&&ids[slot]==e&&fall[slot]==-1);++owners[slot];}}
   for(int slot=0;slot<N;++slot)assert(owners[slot]==(ids[slot]>=0&&formats[ids[slot]]==16?1:0));
  };
  run(false);std::vector<float>baseline(N*D),actual(N*D);CK(hipMemcpy(baseline.data(),dy,baseline.size()*4,hipMemcpyDeviceToHost));run(true);CK(hipMemcpy(actual.data(),dy,actual.size()*4,hipMemcpyDeviceToHost));check_ownership();assert(!memcmp(baseline.data(),actual.data(),actual.size()*4));for(float v:actual)assert(std::isfinite(v));
  for(int t=0;t<Q;++t)CK(ds41_mixed::launch(dp,df,di+t*R,dx+t*R*D,dr+t*R,dy+t*R*D,ws,D,H,R,E,D,10,0));CK(hipMemcpy(actual.data(),dy,actual.size()*4,hipMemcpyDeviceToHost));assert(!memcmp(baseline.data(),actual.data(),actual.size()*4));
  // Invalid route ownership and masked/zero routing preserve the same outputs.
  auto masked=ids;masked[0]=-1;CK(hipMemcpy(di,masked.data(),N*4,hipMemcpyHostToDevice));run(false);CK(hipMemcpy(baseline.data(),dy,baseline.size()*4,hipMemcpyDeviceToHost));run(true);CK(hipMemcpy(actual.data(),dy,actual.size()*4,hipMemcpyDeviceToHost));assert(!memcmp(baseline.data(),actual.data(),actual.size()*4));CK(hipMemcpy(di,ids.data(),N*4,hipMemcpyHostToDevice));
  std::vector<float>times[2];hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));
  for(int rep=0;rep<9;++rep)for(int j=0;j<2;++j){const int mode=(rep+j)%2;CK(hipEventRecord(a));run(mode!=0);CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));if(rep>=2)times[mode].push_back(ms);}
  for(auto&sample:times)std::sort(sample.begin(),sample.end());printf("RESULT scenario=%d q=%d kind=%s experts=%d count1=%d count2=%d count3=%d baseline_ms=%.6f fixed_three_ms=%.6f speedup=%.3f bitexact_baseline=1 bitexact_q1=1 invalid_route_exact=1 disjoint_ownership=1 unique_payload_bytes=%zu\n",scenario,Q,kind==0?"compact":kind==3?"native":"mixed",E,c1,c2,c3,times[0][3],times[1][3],times[0][3]/times[1][3],payload);fflush(stdout);
  CK(hipEventDestroy(a));CK(hipEventDestroy(b));CK(hipFree(dp));CK(hipFree(df));CK(hipFree(triples));CK(hipFree(fallback));for(void*p:owners)CK(hipFree(p));
 }
 std::vector<uint8_t>guard(256);CK(hipMemcpy(guard.data(),workspace+bytes,256,hipMemcpyDeviceToHost));for(auto v:guard)assert(v==0x5a);
 CK(hipFree(workspace));CK(hipFree(dx));CK(hipFree(dr));CK(hipFree(di));CK(hipFree(dy));
}
