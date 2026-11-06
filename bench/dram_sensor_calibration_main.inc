#include <chrono>
#include <thread>
static uint64_t mono(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static void verify(uint64_t*out,size_t bytes,unsigned repeat){
 std::vector<uint64_t>actual(blocks);H(hipMemcpy(actual.data(),out,blocks*8,hipMemcpyDeviceToHost));uint64_t total=0,n=bytes/16;
 for(int b=0;b<blocks;b++){uint64_t expected=0;for(uint64_t first=uint64_t(b)*threads;first<n;first+=uint64_t(blocks)*threads){uint64_t m=std::min<uint64_t>(threads,n-first);expected+=uint64_t((__uint128_t(16)*(m*__uint128_t(first)+m*__uint128_t(m-1)/2)+6*m)*repeat);}if(actual[b]!=expected){fprintf(stderr,"BLOCK_CHECK_FAIL block%d\n",b);exit(3);}total+=actual[b];}
 uint64_t words=bytes/4,expected=uint64_t(__uint128_t(words)*(words-1)/2*repeat);if(total!=expected)exit(4);printf("CHECK full_output_words%d CPU_mod64_exact1 checksum%llu\n",blocks,(unsigned long long)total);
}
int main(int argc,char**argv){setvbuf(stdout,nullptr,_IONBF,0);if(argc!=2||strcmp(argv[1],"--run"))return 2;
 uint32_t*large,*cache;uint64_t*out;constexpr size_t largebytes=size_t(2)<<30,cachebytes=size_t(64)<<20;H(hipMalloc(&large,largebytes));H(hipMalloc(&cache,cachebytes));H(hipMalloc(&out,blocks*8));cache_request_init<<<blocks,threads>>>(large,largebytes/4);cache_request_init<<<blocks,threads>>>(cache,cachebytes/4);H(hipDeviceSynchronize());hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));
 printf("PHASE_BEGIN nameidle mono_ns%llu\n",(unsigned long long)mono());std::this_thread::sleep_for(std::chrono::seconds(4));printf("PHASE_END nameidle mono_ns%llu\n",(unsigned long long)mono());
 struct Phase{const char*name;uint32_t*p;size_t bytes;unsigned repeat;double target;};
 for(auto ph:{Phase{"large16",large,largebytes,1,16e9},Phase{"large40",large,largebytes,1,40e9},Phase{"large_sat",large,largebytes,1,0},Phase{"cache64MiB",cache,cachebytes,64,0}}){
  uint64_t begin=mono(),calls=0,logical=0;double gpums=0;printf("PHASE_BEGIN name%s mono_ns%llu bytes%zu repeats%u target_Bps%.0f\n",ph.name,(unsigned long long)begin,ph.bytes,ph.repeat,ph.target);
  while(mono()-begin<6000000000ULL){uint64_t callbegin=mono();H(hipEventRecord(a));cache_request_read<<<blocks,threads>>>((uint4*)ph.p,ph.bytes/16,ph.repeat,out);H(hipEventRecord(b));H(hipEventSynchronize(b));float ms;H(hipEventElapsedTime(&ms,a,b));uint64_t kernelend=mono();calls++;logical+=ph.bytes*ph.repeat;gpums+=ms;
   printf("CALL name%s begin_ns%llu end_ns%llu gpu_ms%.9g logical_bytes%llu\n",ph.name,(unsigned long long)callbegin,(unsigned long long)kernelend,ms,(unsigned long long)(ph.bytes*ph.repeat));
   if(ph.target){uint64_t deadline=begin+uint64_t(double(logical)/ph.target*1e9);std::this_thread::sleep_until(std::chrono::steady_clock::time_point(std::chrono::nanoseconds(deadline)));}
  }
  uint64_t end=mono();printf("PHASE_END name%s mono_ns%llu begin_ns%llu calls%llu logical_bytes%llu event_ms%.9g kernel_GBs%.9g host_duty_GBs%.9g\n",ph.name,(unsigned long long)end,(unsigned long long)begin,(unsigned long long)calls,(unsigned long long)logical,gpums,logical/gpums/1e6,logical/double(end-begin));verify(out,ph.bytes,ph.repeat);
 }
 H(hipEventDestroy(a));H(hipEventDestroy(b));H(hipFree(out));H(hipFree(cache));H(hipFree(large));puts("PASS sensor_calibration unchanged_device_kernels full_output_CPU_mod64");}
