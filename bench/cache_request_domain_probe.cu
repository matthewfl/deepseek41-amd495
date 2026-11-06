// Diagnostic cache/request-domain probe. No production code or memory-policy changes.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#define H(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));exit(1);}}while(0)
constexpr int blocks=640,threads=256;
__global__ void cache_request_init(uint32_t*p,size_t n){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)p[i]=uint32_t(i);}
extern "C" __global__ void cache_request_read(const uint4*p,size_t n,unsigned repeats,uint64_t*out){
 uint64_t s=0;
#pragma unroll 1
 for(unsigned r=0;r<repeats;++r){
  // Compiler ordering only: no volatile/global-coherency/cache-bypass hint.
  // Prevent loop-invariant load hoisting; every load contributes to checksum.
  asm volatile("":::"memory");
  for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){uint4 a=p[i];s+=uint64_t(a.x)+a.y+a.z+a.w;}
 }
 __shared__ uint64_t v[threads];v[threadIdx.x]=s;__syncthreads();for(int k=threads/2;k;k>>=1){if(threadIdx.x<k)v[threadIdx.x]+=v[threadIdx.x+k];__syncthreads();}if(!threadIdx.x)out[blockIdx.x]=v[0];
}
int main(int argc,char**argv){bool run=false;size_t bytes=0;unsigned repeats=1,warmup=6;
 for(int a=1;a<argc;a++){if(!strcmp(argv[a],"--run"))run=true;else if(a+1<argc&&!strcmp(argv[a],"--bytes"))bytes=strtoull(argv[++a],nullptr,10);else if(a+1<argc&&!strcmp(argv[a],"--repeat"))repeats=strtoul(argv[++a],nullptr,10);else if(a+1<argc&&!strcmp(argv[a],"--warmup"))warmup=strtoul(argv[++a],nullptr,10);else{fprintf(stderr,"bad argument\n");return 2;}}
 if(!run||bytes%16||bytes>2147483648ULL||!repeats||repeats>8192||warmup>12){fprintf(stderr,"explicit --run --bytes [0..2GiB,multiple16] --repeat [1..8192] required\n");return 2;}
 uint32_t*p;uint64_t*out;H(hipMalloc(&p,bytes?bytes:16));H(hipMalloc(&out,blocks*8));cache_request_init<<<blocks,threads>>>(p,bytes/4);H(hipDeviceSynchronize());hipPointerAttribute_t attr{};H(hipPointerGetAttributes(&attr,p));printf("SETUP bytes=%zu repeat=%u logical_bytes=%llu warmups=%u selected_matching_ordinal=%u hipMalloc1 pointer_type=%d blocks=%d threads=%d\n",bytes,repeats,(unsigned long long)bytes*repeats,warmup,warmup+1,int(attr.type),blocks,threads);
 for(unsigned i=0;i<warmup;i++)cache_request_read<<<blocks,threads>>>((uint4*)p,bytes/16,repeats,out);H(hipDeviceSynchronize());hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));H(hipEventRecord(a));cache_request_read<<<blocks,threads>>>((uint4*)p,bytes/16,repeats,out);H(hipEventRecord(b));H(hipEventSynchronize(b));float ms;H(hipEventElapsedTime(&ms,a,b));std::vector<uint64_t>r(blocks);H(hipMemcpy(r.data(),out,blocks*8,hipMemcpyDeviceToHost));uint64_t actual=0;for(auto v:r)actual+=v;uint64_t n=bytes/4;uint64_t expected=uint64_t((__uint128_t(n)*(n-1)/2)*repeats);if(actual!=expected){fprintf(stderr,"CHECKSUM_FAIL got%llu expected%llu\n",(unsigned long long)actual,(unsigned long long)expected);return 3;}
 printf("RESULT bytes=%zu repeat=%u logical_bytes=%llu event_ms=%.9g effective_GBs=%.9g checksum=%llu CPU_mod64_exact1 output_bytes=%d not_physical_DDR1\n",bytes,repeats,(unsigned long long)bytes*repeats,ms,double(bytes)*repeats/ms/1e6,(unsigned long long)actual,blocks*8);H(hipEventDestroy(a));H(hipEventDestroy(b));H(hipFree(out));H(hipFree(p));}
