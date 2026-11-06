// Metadata/occupancy query ONLY. No kernel launch entry point is called.
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <initializer_list>
#include <stdexcept>
static void ck(hipError_t e){if(e!=hipSuccess){std::fprintf(stderr,"HIP %s\n",hipGetErrorString(e));throw std::runtime_error("query");}}
int main(int argc,char**argv)try{if(argc!=6)return 2;ck(hipInit(0));ck(hipSetDevice(0));int v;ck(hipRuntimeGetVersion(&v));std::printf("runtime %d\n",v);
for(auto a:{hipDeviceAttributeWarpSize,hipDeviceAttributeMultiprocessorCount,hipDeviceAttributeMaxThreadsPerMultiProcessor,hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,hipDeviceAttributeMaxRegistersPerMultiprocessor}){ck(hipDeviceGetAttribute(&v,a,0));std::printf("DEVICE attribute%d value%d\n",int(a),v);}
hipModule_t modules[2];ck(hipModuleLoad(&modules[0],argv[1]));ck(hipModuleLoad(&modules[1],argv[3]));
for(int i=0;i<3;++i){hipFunction_t f;const char*name=argv[i==0?2:i==1?4:5];ck(hipModuleGetFunction(&f,modules[i?1:0],name));std::printf("FUNCTION %s\n",name);for(auto a:{HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,HIP_FUNC_ATTRIBUTE_NUM_REGS,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES}){ck(hipFuncGetAttribute(&v,a,f));std::printf("ATTRIBUTE %d value%d\n",int(a),v);}ck(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&v,f,256,0));std::printf("OCCUPANCY blocks%d block256 dynamic_shared0\n",v);}
ck(hipModuleUnload(modules[1]));ck(hipModuleUnload(modules[0]));std::puts("PASS no_kernel_launch");return 0;}catch(...){return 1;}
