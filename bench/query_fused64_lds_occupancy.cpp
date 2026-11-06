// Module attributes/occupancy only; deliberately contains no kernel launch.
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <stdexcept>
static void ck(hipError_t e){if(e!=hipSuccess){std::fprintf(stderr,"HIP %s\n",hipGetErrorString(e));throw std::runtime_error("HIP query failed");}}
int main(int argc,char**argv)try{if(argc!=3)return 2;ck(hipInit(0));ck(hipSetDevice(0));int runtime=0;ck(hipRuntimeGetVersion(&runtime));std::printf("runtime %d\n",runtime);
for(auto a:{hipDeviceAttributeWarpSize,hipDeviceAttributeMultiprocessorCount,hipDeviceAttributeMaxThreadsPerMultiProcessor,hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,hipDeviceAttributeMaxSharedMemoryPerBlock,hipDeviceAttributeMaxRegistersPerMultiprocessor}){int v=0;ck(hipDeviceGetAttribute(&v,a,0));std::printf("device_attribute %d value %d\n",int(a),v);}
for(int i=1;i<3;++i){hipModule_t m;hipFunction_t f;ck(hipModuleLoad(&m,argv[i]));ck(hipModuleGetFunction(&f,m,"_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf"));std::printf("module %d %s\n",i,argv[i]);for(auto a:{HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,HIP_FUNC_ATTRIBUTE_NUM_REGS}){int v=0;ck(hipFuncGetAttribute(&v,a,f));std::printf("function_attribute %d value %d\n",int(a),v);}int blocks=0;ck(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,f,512,0));std::printf("API_active_blocks_per_multiprocessor %d blocksize 512 dynamic_shared 0\n",blocks);ck(hipModuleUnload(m));}std::puts("PASS no_kernel_launch");return 0;}catch(...){return 1;}
