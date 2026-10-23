#include "common/hip_wait_policy.h"
#include <cassert>
#include <cstdio>
int main(){
 // Hook is the first HIP use, matching dedicated server startup ordering.
 setenv("LUCE_DS41_HIP_BLOCKING_WAIT","1",1);
 luce::common::configure_private_hip_wait_policy(true,false,0);
 unsigned flags=0;assert(hipGetDeviceFlags(&flags)==hipSuccess);assert((flags&hipDeviceScheduleMask)==hipDeviceScheduleBlockingSync);
 void *memory=nullptr;assert(hipMalloc(&memory,65536)==hipSuccess);
 hipStream_t stream;assert(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking)==hipSuccess);
 assert(hipMemsetAsync(memory,0x5a,65536,stream)==hipSuccess);assert(hipStreamSynchronize(stream)==hipSuccess);
 unsigned char bytes[4096];assert(hipMemcpy(bytes,memory,sizeof(bytes),hipMemcpyDeviceToHost)==hipSuccess);
 for(auto value:bytes)assert(value==0x5a);
 assert(hipGetDeviceFlags(&flags)==hipSuccess);assert((flags&hipDeviceScheduleMask)==hipDeviceScheduleBlockingSync);
 assert(hipStreamDestroy(stream)==hipSuccess);assert(hipFree(memory)==hipSuccess);
 puts("HIP wait startup actual flags4 + stream completion/readback PASS");
}
