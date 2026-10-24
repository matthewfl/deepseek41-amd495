#include <hip/hip_runtime.h>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cassert>
#include <cstring>
#include <cmath>
static __global__ void quant_query(const float* q,unsigned* packed,float* scale) {
 __shared__ float maxima[256];int tid=threadIdx.x;float m=0;
 for(int i=tid;i<5120;i+=256)m=fmaxf(m,fabsf(q[i]));maxima[tid]=m;__syncthreads();
 for(int d=128;d;d/=2){if(tid<d)maxima[tid]=fmaxf(maxima[tid],maxima[tid+d]);__syncthreads();}
 float s=maxima[0]>0?maxima[0]/127.f:1.f;if(tid==0)*scale=s;
 int total=0;
 for(int word=tid;word<1280;word+=256){int group=word%160,j=word/160;unsigned v=0;
  for(int b=0;b<4;b++){int a=__float2int_rn(q[group*32+j+8*b]/s);a=max(-127,min(127,a));total+=a;v|=(unsigned(a)&255)<<(b*8);}
  packed[word]=v;
 }
 maxima[tid]=float(total);__syncthreads();
 for(int d=128;d;d/=2){if(tid<d)maxima[tid]+=maxima[tid+d];__syncthreads();}
 if(tid==0)scale[1]=maxima[0];
}
template<int WARPS,int ROWS> static __global__ void scan_dot(const unsigned* w,const float* scales,
 const unsigned* q,const float* qs,float* out, int vocab) {
 int lane=threadIdx.x%32;int first=(blockIdx.x*WARPS+threadIdx.x/32)*ROWS;
 int sums[ROWS]={0};
 #pragma unroll
 for(int j=0;j<5;j++) {
  int col=j*32+lane;
  #pragma unroll
  for(int r=0;r<ROWS;r++) {int row=first+r;if(row<vocab){unsigned v=w[row*160+col];int acc=sums[r];
   #pragma unroll
   for(int k=0;k<8;k++) {
    unsigned a=(v>>k)&0x01010101u;
    acc=__builtin_amdgcn_sudot4(false,a,true,q[k*160+col],acc,false);
   }
   sums[r]=acc;
  }}
 }
 #pragma unroll
 for(int r=0;r<ROWS;r++){int a=sums[r];for(int d=16;d;d/=2)a+=__shfl_down(a,d,32);if(lane==0&&first+r<vocab)out[first+r]=(float(a)*2.f-qs[1])*scales[first+r]*(*qs);}
}
template<int Q,int WARPS,int ROWS> static __global__ void scan_batch(const unsigned* w,const float* scales,
 const unsigned* q,const float* qs,float* out, int vocab) {
 int lane=threadIdx.x%32;int first=(blockIdx.x*WARPS+threadIdx.x/32)*ROWS;
 int sums[Q][ROWS]={0};
 #pragma unroll
 for(int j=0;j<5;j++) {
  int col=j*32+lane;
  #pragma unroll
  for(int r=0;r<ROWS;r++) {int row=first+r;if(row<vocab){unsigned v=w[row*160+col];for(int z=0;z<Q;++z){int acc=sums[z][r];
   #pragma unroll
   for(int k=0;k<8;k++) {
    unsigned a=(v>>k)&0x01010101u;
    acc=__builtin_amdgcn_sudot4(false,a,true,q[z*1280+k*160+col],acc,false);
   }
   sums[z][r]=acc;}
  }}
 }
 #pragma unroll
 for(int z=0;z<Q;++z) for(int r=0;r<ROWS;r++){int a=sums[z][r];for(int d=16;d;d/=2)a+=__shfl_down(a,d,32);if(lane==0&&first+r<vocab)out[z*vocab+first+r]=(float(a)*2.f-qs[z*2+1])*scales[first+r]*qs[z*2];}
}

// Keep the production absmax/RNE contract; only the INT8 storage changes.
__global__ void quant_planes(const float *q,unsigned *planes,float *scale) {
 __shared__ float maxima[256];int tid=threadIdx.x,lane=tid%32,warp=tid/32;float m=0;
 for(int i=tid;i<5120;i+=256)m=fmaxf(m,fabsf(q[i]));maxima[tid]=m;__syncthreads();
 for(int d=128;d;d/=2){if(tid<d)maxima[tid]=fmaxf(maxima[tid],maxima[tid+d]);__syncthreads();}
 float s=maxima[0]>0?maxima[0]/127.f:1.f;if(tid==0)*scale=s;
 int total=0;
 for(int group=warp;group<160;group+=8) {
  int a=__float2int_rn(q[group*32+lane]/s);a=max(-127,min(127,a));total+=a;
  #pragma unroll
  for(int bit=0;bit<8;++bit){unsigned word=unsigned(__ballot((unsigned(a)>>bit)&1));if(lane==0)planes[bit*160+group]=word;}
 }
 maxima[tid]=float(total);__syncthreads();
 for(int d=128;d;d/=2){if(tid<d)maxima[tid]+=maxima[tid+d];__syncthreads();}
 if(tid==0)scale[1]=maxima[0];
}
template<int Q> __global__ void scan_pop(const unsigned *w,const float *scales,const unsigned *planes,
 const float *qs,float *out,int vocab) {
 constexpr int ROWS=4,WARPS=4;int lane=threadIdx.x%32;int first=(blockIdx.x*WARPS+threadIdx.x/32)*ROWS;
 int sums[Q][ROWS]={0};
 #pragma unroll
 for(int j=0;j<5;++j) {
  int col=j*32+lane;
  #pragma unroll
  for(int r=0;r<ROWS;++r)if(first+r<vocab) {
   unsigned v=w[(first+r)*160+col];
   #pragma unroll
   for(int z=0;z<Q;++z) {
    int a=sums[z][r];
    #pragma unroll
    for(int bit=0;bit<7;++bit)a+=__popc(v&planes[z*1280+bit*160+col])<<bit;
    a-=__popc(v&planes[z*1280+7*160+col])<<7;sums[z][r]=a;
   }
  }
 }
 #pragma unroll
 for(int z=0;z<Q;++z)for(int r=0;r<ROWS;++r){int a=sums[z][r];for(int d=16;d;d/=2)a+=__shfl_down(a,d,32);if(lane==0&&first+r<vocab)out[z*vocab+first+r]=(float(a)*2.f-qs[z*2+1])*scales[first+r]*qs[z*2];}
}
__global__ void pressure(unsigned *p,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)p[i]=p[i]*1664525u+1013904223u;}
static void checked(hipError_t e){assert(e==hipSuccess);}
int main(){
 setvbuf(stdout,nullptr,_IONBF,0);constexpr int V=129280;
 unsigned *w,*qw,*planes,*trash;float *sc,*q,*qs,*ps,*a,*b;
 checked(hipMalloc(&w,V*160*4));checked(hipMalloc(&qw,3*1280*4));checked(hipMalloc(&planes,3*1280*4));
 checked(hipMalloc(&sc,V*4));checked(hipMalloc(&q,3*5120*4));checked(hipMalloc(&qs,6*4));checked(hipMalloc(&ps,6*4));
 checked(hipMalloc(&a,3*V*4));checked(hipMalloc(&b,3*V*4));checked(hipMalloc(&trash,128<<20));
 std::vector<unsigned> hw(V*160);unsigned rng=17;for(auto &x:hw){rng=rng*1664525u+1013904223u;x=rng;}
 std::vector<float> hq(3*5120),hs(V);for(int i=0;i<V;++i)hs[i]=.01f+float(i%113)*.001f;
 checked(hipMemcpy(w,hw.data(),hw.size()*4,hipMemcpyHostToDevice));checked(hipMemcpy(sc,hs.data(),hs.size()*4,hipMemcpyHostToDevice));checked(hipMemset(trash,1,128<<20));
 hipEvent_t start,end;checked(hipEventCreate(&start));checked(hipEventCreate(&end));
 for(int cohort=0;cohort<3;++cohort) {
  for(int i=0;i<int(hq.size());++i)hq[i]=cohort==0?sinf(i*.073f)*((i%11)+1):cohort==1?0.f:float(i%2?-1:1)*(i%127+.5f);
  if(cohort==2)for(int z=0;z<3;++z)hq[z*5120]=127.f;
  checked(hipMemcpy(q,hq.data(),hq.size()*4,hipMemcpyHostToDevice));
  for(int n:{1,2,3}) {
   auto run=[&](bool pop){for(int z=0;z<n;++z){if(pop)quant_planes<<<1,256>>>(q+z*5120,planes+z*1280,ps+z*2);else quant_query<<<1,256>>>(q+z*5120,qw+z*1280,qs+z*2);}
    if(pop){if(n==1)scan_pop<1><<<(V+15)/16,128>>>(w,sc,planes,ps,b,V);else if(n==2)scan_pop<2><<<(V+15)/16,128>>>(w,sc,planes,ps,b,V);else scan_pop<3><<<(V+15)/16,128>>>(w,sc,planes,ps,b,V);}
    else {if(n==1)scan_dot<4,4><<<(V+15)/16,128>>>(w,sc,qw,qs,a,V);else if(n==2)scan_batch<2,4,4><<<(V+15)/16,128>>>(w,sc,qw,qs,a,V);else scan_batch<3,4,4><<<(V+15)/16,128>>>(w,sc,qw,qs,a,V);}
   };
   run(false);run(true);checked(hipDeviceSynchronize());
   std::vector<float> ha(n*V),hb(n*V),hqs(n*2),hps(n*2);std::vector<unsigned> hwords(n*1280),hplanes(n*1280);
   checked(hipMemcpy(ha.data(),a,ha.size()*4,hipMemcpyDeviceToHost));checked(hipMemcpy(hb.data(),b,hb.size()*4,hipMemcpyDeviceToHost));assert(!memcmp(ha.data(),hb.data(),ha.size()*4));
   checked(hipMemcpy(hqs.data(),qs,hqs.size()*4,hipMemcpyDeviceToHost));checked(hipMemcpy(hps.data(),ps,hps.size()*4,hipMemcpyDeviceToHost));assert(!memcmp(hqs.data(),hps.data(),hqs.size()*4));
   checked(hipMemcpy(hwords.data(),qw,hwords.size()*4,hipMemcpyDeviceToHost));checked(hipMemcpy(hplanes.data(),planes,hplanes.size()*4,hipMemcpyDeviceToHost));
   for(int z=0;z<n;++z)for(int g=0;g<160;++g)for(int pos=0;pos<32;++pos){unsigned byte=0;for(int bit=0;bit<8;++bit)byte|=((hplanes[z*1280+bit*160+g]>>pos)&1)<<bit;assert(byte==((hwords[z*1280+(pos%8)*160+g]>>(8*(pos/8)))&255));}
   printf("correct cohort=%d q=%d full_scores_bitexact=1 quant_bytes_bitexact=1 scale_sum_bitexact=1\n",cohort,n);
   if(cohort)continue;
   for(int cold:{0,1}) {
    std::vector<float> times[2];for(int warm=0;warm<3;++warm){run(false);run(true);}checked(hipDeviceSynchronize());
    for(int rep=0;rep<31;++rep)for(int z=0;z<2;++z){bool pop=(rep+z)%2;if(cold)pressure<<<(128<<20)/4/256,256>>>(trash,(128<<20)/4);checked(hipEventRecord(start));run(pop);checked(hipEventRecord(end));checked(hipEventSynchronize(end));float ms;checked(hipEventElapsedTime(&ms,start,end));times[pop].push_back(ms);}
    for(auto &v:times)std::sort(v.begin(),v.end());printf("timing q=%d pressure=%d samples=31 dot_median_ms=%.9f pop_median_ms=%.9f saving_ms=%.9f includes_quantization=1\n",n,cold,times[0][15],times[1][15],times[0][15]-times[1][15]);
   }
  }
 }
 checked(hipGetLastError());checked(hipEventDestroy(start));checked(hipEventDestroy(end));for(void *p:{(void*)w,(void*)qw,(void*)planes,(void*)trash,(void*)sc,(void*)q,(void*)qs,(void*)ps,(void*)a,(void*)b})checked(hipFree(p));
}
