#include "deepseek4_roctx.h"
#include <hip/hip_runtime.h>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <thread>
using namespace luce::common;
__global__ void profile_prologue(int *x) { *x = 1; }
__global__ void profile_selected(int *x) { *x += 2; }
__global__ void profile_epilogue(int *x) { *x += 4; }
int main() {
    assert(hipSetDeviceFlags(hipDeviceScheduleBlockingSync) == hipSuccess);
    int *x; assert(hipMalloc(&x, sizeof(int)) == hipSuccess);
    // The warmup gate resolves requested controls but does not resume tracing.
    { DeepSeek4ProfilerRegion warmup(12); }
    auto wall = std::chrono::steady_clock::now(); auto cpu = std::clock();
    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::printf("paused_cpu_s=%.6f paused_wall_s=%.6f\n", double(std::clock()-cpu)/CLOCKS_PER_SEC,
        std::chrono::duration<double>(std::chrono::steady_clock::now()-wall).count());
    profile_prologue<<<1,1>>>(x); assert(hipDeviceSynchronize() == hipSuccess);
    { DeepSeek4ProfilerRegion selected(65536);
      profile_selected<<<1,1>>>(x); assert(hipDeviceSynchronize() == hipSuccess); }
    profile_epilogue<<<1,1>>>(x); assert(hipDeviceSynchronize() == hipSuccess);
    int value; assert(hipMemcpy(&value,x,sizeof(value),hipMemcpyDeviceToHost) == hipSuccess);
    assert(value == 7); assert(hipFree(x) == hipSuccess);
}
