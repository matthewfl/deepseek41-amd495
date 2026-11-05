#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define H(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));exit(1);}}while(0)
__global__ void init(uint32_t *p,size_t n){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)p[i]=uint32_t(i);}
__global__ void stream_read(const uint4*p,size_t n,unsigned long long*out){
 unsigned long long s=0;for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){uint4 a=p[i];s+=uint64_t(a.x)+a.y+a.z+a.w;}
 __shared__ unsigned long long v[256];v[threadIdx.x]=s;__syncthreads();for(int k=128;k;k>>=1){if(threadIdx.x<k)v[threadIdx.x]+=v[threadIdx.x+k];__syncthreads();}if(!threadIdx.x)out[blockIdx.x]=v[0];
}
int main(int argc,char**argv){size_t bytes=argc>1?strtoull(argv[1],nullptr,10):2147483648ULL;uint32_t*p;unsigned long long*out;H(hipMalloc(&p,bytes));H(hipMalloc(&out,640*8));init<<<640,256>>>(p,bytes/4);H(hipDeviceSynchronize());hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));std::vector<float>times;for(int t=0;t<12;t++){H(hipEventRecord(a));stream_read<<<640,256>>>((uint4*)p,bytes/16,out);H(hipEventRecord(b));H(hipEventSynchronize(b));float ms;H(hipEventElapsedTime(&ms,a,b));if(t>=3)times.push_back(ms);}std::vector<unsigned long long>r(640);H(hipMemcpy(r.data(),out,640*8,hipMemcpyDeviceToHost));unsigned long long sum=0;for(auto v:r)sum+=v;size_t n=bytes/4;unsigned long long expected=uint64_t(n)*(n-1)/2;if(sum!=expected){fprintf(stderr,"checksum fail %llu %llu\n",sum,expected);return 2;}std::sort(times.begin(),times.end());printf("bytes=%zu median_ms=%.6f effective_GBps=%.3f min_ms=%.6f max_ms=%.6f checksum=%llu exact=1\n",bytes,times[4],bytes/1e6/times[4],times.front(),times.back(),sum);H(hipFree(out));H(hipFree(p));}
