// Numerical-only q8/q12 FFN fixture: no journal or graph-owner admission.
#include "ggml-cuda/ds41-mixed-kernels/native/ds41_batched_mixed_ffn.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <random>
#include <vector>


#define CK(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"line%d %s\n",__LINE__,hipGetErrorString(e));abort();}}while(0)



constexpr int D=5120,H=2304,E=72,R=6,MAX=72;
template<class T>T* upload(const std::vector<T>&v){T*p;CK(hipMalloc(&p,v.size()*sizeof(T)));CK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));return p;}
template<class T>T* alloc(size_t n){T*p;CK(hipMalloc(&p,n*sizeof(T)));return p;}
int main(){std::mt19937 rng(495);std::vector<void*> owned;std::vector<uint64_t>ptr(6*E);std::vector<uint8_t>formats(E,16);
 // Independent >L2 payloads. Sparse native experts exercise six-pointer ownership.
 for(int e=0;e<E;++e){bool native=e%16==0;formats[e]=native?4:16;for(int p=0;p<(native?6:3);++p){size_t bytes=p>=3?size_t(D)*H/32:native?size_t(D)*H/2:size_t(D)*H/256*(p==2?84:66);std::vector<uint8_t>v(bytes);for(auto&z:v)z=rng();
 if(p>=3)std::fill(v.begin(),v.end(),121);else if(!native){auto scale=__float2half(.002f);int stride=p==2?84:66;for(size_t at=0;at<bytes;at+=stride){memcpy(v.data()+at+(p==2?80:0),&scale,2);if(p==2)memcpy(v.data()+at+82,&scale,2);}}
 auto*g=upload(v);owned.push_back(g);ptr[p*E+e]=uint64_t(g);}}
 auto*dp=upload(ptr);auto*df=upload(formats);auto*di=alloc<int>(MAX);
 std::vector<float>input(MAX*D),weights(MAX);for(int t=0;t<12;++t){for(int i=0;i<D;++i)input[t*R*D+i]=(int(rng()%20001)-10000)*.0001f;for(int r=1;r<R;++r)std::copy_n(input.data()+t*R*D,D,input.data()+(t*R+r)*D);}for(int i=0;i<MAX;++i)weights[i]=(i%11==0)?0.f:float((i%7)+1)/30;
 auto*dx=upload(input);auto*dr=upload(weights);auto*dy=alloc<float>(MAX*D);const size_t bytes=ds41_mixed::wide_workspace_bytes(D,H,MAX);auto*wbase=alloc<uint8_t>(bytes+256);auto w=ds41_mixed::wide_workspace_from_buffer(wbase,D,H,MAX);
 assert(bytes && !ds41_mixed::wide_workspace_bytes(D,H,73));assert(!ds41_mixed::wide_workspace_bytes(255,H,MAX));
 CK(hipMemset(wbase+bytes,0x5a,256));
 auto run=[&](int q,int mode){int n=q*R;if(mode==0)CK(ds41_mixed::launch_batched_wide(dp,df,di,dx,dr,dy,w,D,H,n,E,D,10,0));
 else for(int t=0;t<q;t+=(mode==1?1:4)){int count=std::min(mode==1?1:4,q-t);if(mode==1)CK(ds41_mixed::launch(dp,df,di+t*R,dx+t*R*D,dr+t*R,dy+t*R*D,w,D,H,R,E,D,10,0));else CK(ds41_mixed::launch_batched(dp,df,di+t*R,dx+t*R*D,dr+t*R,dy+t*R*D,w,D,H,count*R,E,D,10,0));}};
 for(int q:{8,12})for(int overlap:{0,1,2}){int n=q*R;std::vector<int>ids(n);for(int t=0;t<q;++t)for(int r=0;r<R;++r)ids[t*R+r]=overlap==2?r:overlap==1?(r<3?r:3+t*3+r-3):t*R+r;CK(hipMemcpy(di,ids.data(),n*4,hipMemcpyHostToDevice));
 run(q,1);std::vector<float>ref(n*D),got(n*D);CK(hipMemcpy(ref.data(),dy,ref.size()*4,hipMemcpyDeviceToHost));for(float z:ref)assert(std::isfinite(z));
 for(int mode:{0,2}){run(q,mode);CK(hipMemcpy(got.data(),dy,got.size()*4,hipMemcpyDeviceToHost));assert(!memcmp(ref.data(),got.data(),got.size()*4));}
 std::vector<float>times[2];hipEvent_t a,b;CK(hipEventCreate(&a));CK(hipEventCreate(&b));for(int rep=0;rep<9;++rep)for(int j=0;j<2;++j){int mode=(rep+j)%2;CK(hipEventRecord(a));run(q,mode?2:0);CK(hipEventRecord(b));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));if(rep>=2)times[mode].push_back(ms);}for(auto&t:times)std::sort(t.begin(),t.end());printf("q=%d overlap=%d wide_ms=%.6f legacy4_ms=%.6f speedup=%.3f bitexact_q1=1 bitexact_legacy4=1\n",q,overlap,times[0][3],times[1][3],times[1][3]/times[0][3]);fflush(stdout);CK(hipEventDestroy(a));CK(hipEventDestroy(b));}
 std::vector<uint8_t>guard(256);CK(hipMemcpy(guard.data(),wbase+bytes,256,hipMemcpyDeviceToHost));for(auto z:guard)assert(z==0x5a);
 // Bound rejection occurs before any launch and preserves legacy32-route API.
 assert(ds41_mixed::launch_batched(dp,df,di,dx,dr,dy,w,D,H,48,E,D,10,0)==hipErrorInvalidValue);
 assert(ds41_mixed::launch_batched_wide(dp,df,di,dx,dr,dy,w,D,H,73,E,D,10,0)==hipErrorInvalidValue);
}
