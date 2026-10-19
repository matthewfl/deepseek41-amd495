#pragma once
#include <algorithm>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>
#define HIP(x)                                                                 \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != hipSuccess)                                                       \
      throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e)); \
  } while (0)
#include "native_kernels.cuh"
using namespace ds41::gpu;
template <class T> struct Device {
  T *ptr{};
  explicit Device(std::size_t count) {
    HIP(hipMalloc(&ptr, count * sizeof(T)));
  }
  ~Device() {
    if (ptr)
      (void)hipFree(ptr);
  }
  Device(const Device &) = delete;
};
struct Events {
  hipEvent_t a{}, b{};
  Events() {
    HIP(hipEventCreate(&a));
    HIP(hipEventCreate(&b));
  }
  ~Events() {
    if (a)
      (void)hipEventDestroy(a);
    if (b)
      (void)hipEventDestroy(b);
  }
};
template <class F> float median(F call) {
  Events event;
  for (int i = 0; i < 5; ++i)
    call();
  HIP(hipDeviceSynchronize());
  std::vector<float> samples;
  for (int i = 0; i < 31; ++i) {
    HIP(hipEventRecord(event.a));
    call();
    HIP(hipEventRecord(event.b));
    HIP(hipEventSynchronize(event.b));
    float ms;
    HIP(hipEventElapsedTime(&ms, event.a, event.b));
    samples.push_back(ms);
  }
  std::sort(samples.begin(), samples.end());
  return samples[15];
}
