// Read kernel and checksum are retained from screen_memory_read_roof.cu.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>
#include "umc_phase_protocol.h"
#define H(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));exit(1);}}while(0)
__global__ void init(uint32_t *p,size_t n){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)p[i]=uint32_t(i);}
__global__ void stream_read(const uint4*p,size_t n,unsigned long long*out){
 unsigned long long s=0;for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){uint4 a=p[i];s+=uint64_t(a.x)+a.y+a.z+a.w;}
 __shared__ unsigned long long v[256];v[threadIdx.x]=s;__syncthreads();for(int k=128;k;k>>=1){if(threadIdx.x<k)v[threadIdx.x]+=v[threadIdx.x+k];__syncthreads();}if(!threadIdx.x)out[blockIdx.x]=v[0];
}
__device__ uint32_t write_value(size_t i,uint32_t seed){return uint32_t(i)*1664525u+1013904223u+seed;}
__global__ void stream_write(uint4*p,size_t n,uint32_t seed){for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){size_t j=4*i;p[i]=make_uint4(write_value(j,seed),write_value(j+1,seed),write_value(j+2,seed),write_value(j+3,seed));}}
int main(){umc_protocol_init();uint32_t*p;void*allocation;unsigned long long*out;constexpr size_t maximum=2ULL<<30;H(hipMalloc(&allocation,maximum+256));p=(uint32_t*)((char*)allocation+128);H(hipMalloc(&out,640*8));hipStream_t stream;H(hipStreamCreate(&stream));hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));
 auto read_check=[&](size_t bytes){std::vector<unsigned long long>v(640);H(hipMemcpy(v.data(),out,640*8,hipMemcpyDeviceToHost));unsigned long long sum=0;for(auto x:v)sum+=x;size_t n=bytes/4;assert(sum==uint64_t(n)*(n-1)/2);return sum;};
 auto write_check=[&](size_t bytes,uint32_t seed){std::vector<uint32_t>v((32<<20)/4);uint64_t checksum=0;for(size_t offset=0;offset<bytes;offset+=32<<20){size_t count=std::min(bytes-offset,size_t(32<<20))/4;H(hipMemcpy(v.data(),p+offset/4,count*4,hipMemcpyDeviceToHost));for(size_t j=0;j<count;++j){uint32_t expected=uint32_t(offset/4+j)*1664525u+1013904223u+seed;assert(v[j]==expected);checksum+=v[j];}}assert(checksum);return checksum;};
 auto guard_set=[&](size_t bytes){H(hipMemset(allocation,0x5a,128));H(hipMemset((char*)p+bytes,0x5a,128));};
 auto guard_check=[&](size_t bytes){uint32_t v[32];for(const void*address:{allocation,(void*)((char*)p+bytes)}){H(hipMemcpy(v,address,128,hipMemcpyDeviceToHost));for(auto x:v)assert(x==0x5a5a5a5a);}};
 auto idle=[&](const char*name){umc_ready(name,"\"traffic_kind\":\"idle\",\"buffer_bytes\":0,\"repeats\":0,\"gpu_ms\":0,\"child_wall_ns\":null,\"logical_read_bytes\":0,\"logical_write_bytes\":0");auto start=std::chrono::steady_clock::now();std::this_thread::sleep_for(std::chrono::milliseconds(1100));auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();umc_done(name,"\"traffic_kind\":\"idle\",\"buffer_bytes\":0,\"repeats\":0,\"gpu_ms\":0,\"child_wall_ns\":"+std::to_string(ns)+",\"logical_read_bytes\":0,\"logical_write_bytes\":0");};
 idle("idle_before");
 for(int kind=0;kind<3;++kind)for(size_t bytes:(kind==2?std::vector<size_t>{8ULL<<20}:std::vector<size_t>{512ULL<<20,1ULL<<30,2ULL<<30})){
  bool write=kind==1,cache=kind==2;const std::string phase=cache?"read_cache_8MiB":std::string(write?"write_":"read_")+(bytes==(512ULL<<20)?"512MiB":bytes==(1ULL<<30)?"1GiB":"2GiB");const std::string traffic=cache?"cache_read":write?"write":"read";const int bundle_passes=cache?256:16;constexpr uint64_t fixed_passes=1024;
  init<<<640,256,0,stream>>>(p,bytes/4);H(hipDeviceSynchronize());guard_set(bytes);hipGraph_t graph;hipGraphExec_t exec;H(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal));for(int j=0;j<bundle_passes;++j){if(write)stream_write<<<640,256,0,stream>>>((uint4*)p,bytes/16,17+j);else stream_read<<<640,256,0,stream>>>((uint4*)p,bytes/16,out);}H(hipStreamEndCapture(stream,&graph));H(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));for(int j=0;j<3;++j)H(hipGraphLaunch(exec,stream));H(hipDeviceSynchronize());if(write)write_check(bytes,17+bundle_passes-1);else read_check(bytes);guard_check(bytes);
  auto fields=[&](uint64_t passes,const std::string&gpu,const std::string&wall){return "\"traffic_kind\":\""+traffic+"\",\"buffer_bytes\":"+std::to_string(bytes)+",\"bundle_passes\":"+std::to_string(bundle_passes)+",\"repeats\":"+std::to_string(passes)+",\"gpu_ms\":"+gpu+",\"child_wall_ns\":"+wall+",\"logical_read_bytes\":"+std::to_string(write?0:bytes*passes)+",\"logical_write_bytes\":"+std::to_string(write?bytes*passes:640*8*passes)+",\"source_global_read_payload_bytes\":"+std::to_string(write?0:bytes*passes)+",\"source_global_write_payload_bytes\":"+std::to_string(write?bytes*passes:640*8*passes);};
  umc_ready(phase,fields(cache?0:fixed_passes,"null","null")+",\"precheck_pass\":true,\"adaptive_passes\":"+(cache?"true":"false"));auto start=std::chrono::steady_clock::now();double ms=0;uint64_t launches=0;
  if(!cache){H(hipEventRecord(a,stream));for(int j=0;j<int(fixed_passes/bundle_passes);++j)H(hipGraphLaunch(exec,stream));H(hipEventRecord(b,stream));H(hipEventSynchronize(b));float one;H(hipEventElapsedTime(&one,a,b));ms=one;launches=fixed_passes/bundle_passes;}else while(ms<1100){H(hipEventRecord(a,stream));H(hipGraphLaunch(exec,stream));H(hipEventRecord(b,stream));H(hipEventSynchronize(b));float one;H(hipEventElapsedTime(&one,a,b));ms+=one;++launches;}
  auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();umc_done(phase,fields(launches*bundle_passes,std::to_string(ms),std::to_string(ns))+",\"bundle_launches\":"+std::to_string(launches)+",\"checksum_pending_after_ACK\":true");if(write)write_check(bytes,17+bundle_passes-1);else read_check(bytes);guard_check(bytes);H(hipGraphExecDestroy(exec));H(hipGraphDestroy(graph));
 }
 idle("idle_after");H(hipFree(out));H(hipFree(allocation));H(hipEventDestroy(a));H(hipEventDestroy(b));H(hipStreamDestroy(stream));umc_pass("\"numerical_pass\":true,\"immutable_pass\":null,\"guards_pass\":true");}
