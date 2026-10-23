// Diagnostic only: fresh process per wait mode, no backend/model/runtime changes.
// Build with hipcc -O3 --offload-arch=gfx1151 bench/hip_wait_mode.cpp -o hip-wait-mode.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <utility>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <time.h>
#define HIP(call) do {const auto error=(call);if(error!=hipSuccess)throw std::runtime_error(std::string(#call)+": "+hipGetErrorString(error));}while(0)
// Identical bounded memory/ALU work; state alternates between two allocations.
// Each element remains finite and changing, preventing constant elimination.
template<int FMAS> __global__ void wait_probe(const float *input,float *output,size_t n) {
 const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(i<n) {float x=input[i];for(int k=0;k<FMAS;++k)x=fmaf(x,.99999994f,.000001f);output[i]=x;}
}
static double seconds(timeval t) {return double(t.tv_sec)+double(t.tv_usec)*1e-6;}
static uint64_t monotonic_ns() {timespec t{};if(clock_gettime(CLOCK_MONOTONIC,&t))throw std::runtime_error("clock_gettime");return uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec;}
int main(int argc,char **argv) {
 if(argc<2||argc>4) {std::fprintf(stderr,"Usage: hip-wait-mode {auto|spin|yield|blocking} [rounds1..512] [fmas8|128]\nOne fresh process per mode. Run serialized under ds41-gpu.lock.\n");return 2;}
 try {
  unsigned flags=0;const std::string mode=argv[1];
  if(mode=="auto")flags=hipDeviceScheduleAuto;
  else if(mode=="spin")flags=hipDeviceScheduleSpin;
  else if(mode=="yield")flags=hipDeviceScheduleYield;
  else if(mode=="blocking")flags=hipDeviceScheduleBlockingSync;
  else throw std::runtime_error("unknown wait mode");
  int rounds=128;if(argc>=3){size_t end=0;rounds=std::stoi(argv[2],&end);if(end!=std::strlen(argv[2]))throw std::runtime_error("invalid rounds");}
  if(rounds<1||rounds>512)throw std::runtime_error("rounds must be1..512");
  int fmas=8;if(argc==4){size_t end=0;fmas=std::stoi(argv[3],&end);if(end!=std::strlen(argv[3])||(fmas!=8&&fmas!=128))throw std::runtime_error("fmas must be8 or128");}
  // This is the first HIP call. Do not initialize a backend before it.
  HIP(hipSetDeviceFlags(flags));
  unsigned actual_flags=0;HIP(hipGetDeviceFlags(&actual_flags));
  hipDeviceProp_t device{};HIP(hipGetDeviceProperties(&device,0));
  constexpr size_t bytes=64ULL<<20,elements=bytes/sizeof(float);
  constexpr int kernels=32,threads=256;const unsigned blocks=(elements+threads-1)/threads;
  float *a=nullptr,*b=nullptr;HIP(hipMalloc(&a,bytes));HIP(hipMalloc(&b,bytes));
  HIP(hipMemset(a,0,bytes));HIP(hipMemset(b,0,bytes));
  hipStream_t stream{};HIP(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
  const auto launch=[&](const float *input,float *output) {
   if(fmas==8)hipLaunchKernelGGL(wait_probe<8>,dim3(blocks),dim3(threads),0,stream,input,output,elements);
   else hipLaunchKernelGGL(wait_probe<128>,dim3(blocks),dim3(threads),0,stream,input,output,elements);
  };
  // Ordinary timing events deliberately match normal stream synchronization;
  // BlockingSync event flags would introduce a second independent wait policy.
  hipEvent_t begin{},end{};HIP(hipEventCreate(&begin));HIP(hipEventCreate(&end));
  for(int i=0;i<8;++i){launch(a,b);std::swap(a,b);}HIP(hipStreamSynchronize(stream));
  rusage cpu_begin{},cpu_end{};getrusage(RUSAGE_SELF,&cpu_begin);
  const uint64_t start_ns=monotonic_ns();double gpu_ms=0;
  std::fprintf(stderr,"[hip-wait-mode-begin] mode=%s monotonic_ns=%llu requested_flags=%u actual_flags=%u\n",mode.c_str(),(unsigned long long)start_ns,flags,actual_flags);std::fflush(stderr);
  for(int round=0;round<rounds;++round) {
   HIP(hipEventRecord(begin,stream));
   for(int k=0;k<kernels;++k){launch(a,b);std::swap(a,b);}
   HIP(hipEventRecord(end,stream));HIP(hipStreamSynchronize(stream));
   float elapsed=0;HIP(hipEventElapsedTime(&elapsed,begin,end));gpu_ms+=elapsed;
  }
  const uint64_t end_ns=monotonic_ns();getrusage(RUSAGE_SELF,&cpu_end);
  float first=0,last=0;HIP(hipMemcpy(&first,a,sizeof(float),hipMemcpyDeviceToHost));HIP(hipMemcpy(&last,a+elements-1,sizeof(float),hipMemcpyDeviceToHost));
  if(!std::isfinite(first)||first!=last||first<=0)throw std::runtime_error("GPU result validation failed");
  const double wall_s=double(end_ns-start_ns)*1e-9,user_s=seconds(cpu_end.ru_utime)-seconds(cpu_begin.ru_utime),system_s=seconds(cpu_end.ru_stime)-seconds(cpu_begin.ru_stime);
  std::printf("{\"mode\":\"%s\",\"requested_flags\":%u,\"actual_flags\":%u,\"device\":\"%s\",\"rounds\":%d,\"kernels_per_round\":%d,\"buffer_bytes\":%zu,\"fmas_per_element\":%d,\"begin_monotonic_ns\":%llu,\"end_monotonic_ns\":%llu,\"wall_s\":%.9f,\"hip_event_s\":%.9f,\"process_user_s\":%.9f,\"process_system_s\":%.9f,\"cpu_core_equivalents\":%.6f,\"output_first\":%.9g}\n",mode.c_str(),flags,actual_flags,device.name,rounds,kernels,bytes,fmas,(unsigned long long)start_ns,(unsigned long long)end_ns,wall_s,gpu_ms*.001,user_s,system_s,(user_s+system_s)/wall_s,first);
  HIP(hipEventDestroy(begin));HIP(hipEventDestroy(end));HIP(hipStreamDestroy(stream));HIP(hipFree(a));HIP(hipFree(b));
 }catch(const std::exception &error){std::fprintf(stderr,"hip-wait-mode: %s\n",error.what());return 1;}
}
