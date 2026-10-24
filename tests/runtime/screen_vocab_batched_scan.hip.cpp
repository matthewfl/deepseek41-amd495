#include <hip/hip_runtime.h>
#include <vector>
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

__global__ void pressure(unsigned*p,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)p[i]=p[i]*1664525u+1013904223u;}
int main(){constexpr int V=129280;unsigned *w,*qw,*trash;float *sc,*q,*qs,*a,*b;hipMalloc(&w,V*160*4);hipMalloc(&qw,3*1280*4);hipMalloc(&sc,V*4);hipMalloc(&q,3*5120*4);hipMalloc(&qs,6*4);hipMalloc(&a,3*V*4);hipMalloc(&b,3*V*4);hipMalloc(&trash,128<<20);
std::vector<unsigned> hw(V*160);unsigned rng=17;for(auto&x:hw){rng=rng*1664525u+1013904223u;x=rng;}std::vector<float> hq(3*5120),hs(V);for(int i=0;i<int(hq.size());i++)hq[i]=sinf(i*.073f)*((i%11)+1);for(int i=0;i<V;i++)hs[i]=.01f+float(i%113)*.001f;hipMemcpy(w,hw.data(),hw.size()*4,hipMemcpyHostToDevice);hipMemcpy(sc,hs.data(),hs.size()*4,hipMemcpyHostToDevice);hipMemcpy(q,hq.data(),hq.size()*4,hipMemcpyHostToDevice);hipMemset(trash,1,128<<20);
hipEvent_t start,end;hipEventCreate(&start);hipEventCreate(&end);
for(int n:{2,3}){auto run=[&](bool bat){for(int z=0;z<n;z++)quant_query<<<1,256>>>(q+z*5120,qw+z*1280,qs+z*2);if(bat){if(n==2)scan_batch<2,4,4><<<(V+15)/16,128>>>(w,sc,qw,qs,b,V);else scan_batch<3,4,4><<<(V+15)/16,128>>>(w,sc,qw,qs,b,V);}else for(int z=0;z<n;z++)scan_dot<4,4><<<(V+15)/16,128>>>(w,sc,qw+z*1280,qs+z*2,a+z*V,V);};run(false);run(true);hipDeviceSynchronize();std::vector<float> ha(n*V),hb(n*V);hipMemcpy(ha.data(),a,ha.size()*4,hipMemcpyDeviceToHost);hipMemcpy(hb.data(),b,hb.size()*4,hipMemcpyDeviceToHost);assert(!memcmp(ha.data(),hb.data(),ha.size()*4));double total[2]={};for(int i=0;i<40;i++)for(int j=0;j<2;j++){bool bat=(i+j)%2;pressure<<<(128<<20)/4/256,256>>>(trash,(128<<20)/4);hipEventRecord(start);run(bat);hipEventRecord(end);hipEventSynchronize(end);float ms;hipEventElapsedTime(&ms,start,end);total[bat]+=ms;}printf("q=%d bitexact=1 sequential_ms=%.6f batched_ms=%.6f saving_ms=%.6f\n",n,total[0]/40,total[1]/40,(total[0]-total[1])/40);}
assert(hipGetLastError()==hipSuccess);}
