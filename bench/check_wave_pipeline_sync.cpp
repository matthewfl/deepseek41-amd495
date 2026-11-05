// Synchronization/ownership gate only; not a GEMM throughput benchmark.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#define CK(x) do { auto e=(x); if(e!=hipSuccess){std::fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(e));std::exit(1);} } while(0)
constexpr int producers=128,consumers=256,nt=384,bank_words=7680,stages=160,blocks=80;
__host__ __device__ uint32_t value(int block,int stage,int index){return (uint32_t(block)*7919u+uint32_t(stage)*104729u+uint32_t(index)*2654435761u)&1023u;}
__global__ __launch_bounds__(nt,1) void wave_pipeline_sync(uint32_t*out){
 __shared__ uint32_t banks[2][bank_words];
 const int tid=threadIdx.x,consumer=tid-producers;
 if(tid<producers)for(int i=tid;i<bank_words;i+=producers)banks[0][i]=value(blockIdx.x,0,i);
 __syncthreads();
 uint32_t sum=0;
 for(int s=0;s<stages;++s){
  if(tid<producers){if(s+1<stages)for(int i=tid;i<bank_words;i+=producers)banks[(s+1)&1][i]=value(blockIdx.x,s+1,i);}
  else {for(int i=consumer;i<bank_words;i+=consumers)sum+=banks[s&1][i];}
  // Every thread encounters the same barrier outside role-dependent branches.
  // Previous consumers have finished the bank that producers reuse next turn.
  __syncthreads();
 }
 if(tid>=producers)out[blockIdx.x*consumers+consumer]=sum;
}
int main(){uint32_t*d=nullptr;CK(hipMalloc(&d,blocks*consumers*sizeof(uint32_t)));hipFuncAttributes at{};CK(hipFuncGetAttributes(&at,(const void*)wave_pipeline_sync));std::printf("RESOURCE threads%d producer_waves4 consumer_waves8 LDS%zu VGPR%d private%zu\n",nt,at.sharedSizeBytes,at.numRegs,at.localSizeBytes);
 if(at.sharedSizeBytes!=61440||at.localSizeBytes) return 2;
 std::vector<uint32_t>host(blocks*consumers);
 for(int replay=0;replay<4;++replay){wave_pipeline_sync<<<blocks,nt>>>(d);CK(hipGetLastError());CK(hipDeviceSynchronize());CK(hipMemcpy(host.data(),d,host.size()*sizeof(uint32_t),hipMemcpyDeviceToHost));
 for(int b=0;b<blocks;++b)for(int c=0;c<consumers;++c){uint32_t ref=0;for(int s=0;s<stages;++s)for(int i=c;i<bank_words;i+=consumers)ref+=value(b,s,i);if(host[b*consumers+c]!=ref){std::fprintf(stderr,"FAIL replay%d block%d consumer%d got%u expected%u\n",replay,b,c,host[b*consumers+c],ref);return 3;}}
 std::printf("PASS replay%d full_outputs%zu stages%d banks2 common_barriers161\n",replay,host.size(),stages);
 }
 CK(hipFree(d));return 0;}
