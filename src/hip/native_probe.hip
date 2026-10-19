#include "ds41/expert_store.hpp"
#include "ds41/native_formats.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <hip/hip_runtime.h>
#include <iostream>
#include <stdexcept>
#include <vector>
#define HIP(x)                                                                 \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != hipSuccess)                                                       \
      throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e)); \
  } while (0)
__device__ float fp8(unsigned x) {
  unsigned sign = x & 128, e = (x & 127) >> 3, m = x & 7;
  if ((x & 127) == 127)
    return __uint_as_float(0x7fc00000u);
  if (!e)
    return sign ? -float(m) * (1.0f / 512) : float(m) * (1.0f / 512);
  return __uint_as_float((sign << 24) | ((e + 120) << 23) | (m << 20));
}
__device__ unsigned encode_fp8(float x) {
  unsigned sign = __float_as_uint(x) >> 31;
  float v = fminf(fabsf(x), 448.0f);
  unsigned lo = 0, hi = 126;
  while (lo < hi) {
    unsigned mid = (lo + hi) / 2;
    if (fp8(mid) < v)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo) {
    float a = v - fp8(lo - 1), b = fp8(lo) - v;
    if (a < b || (a == b && !((lo - 1) & 1)))
      --lo;
  }
  return lo | (sign << 7);
}
__device__ float scale8(unsigned code) {
  if (code == 255)
    return __uint_as_float(0x7fc00000u);
  return __uint_as_float(code ? code << 23 : 0x00400000u);
}
__global__ void activation_quant(const std::uint16_t *x, std::uint8_t *q,
                                 std::uint8_t *scales, int groups) {
  int group = int(blockIdx.x) * 4 + int(threadIdx.x) / 32,
      lane = int(threadIdx.x) % 32;
  if (group >= groups)
    return;
  float value = __uint_as_float(unsigned(x[group * 32 + lane]) << 16),
        maximum = fabsf(value);
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
  maximum = fmaxf(maximum, 1e-4f);
  unsigned bits = __float_as_uint(maximum * (1.0f / 448.0f));
  unsigned exponent = ((bits >> 23) & 255) + ((bits & 0x7fffff) != 0);
  if (lane == 0)
    scales[group] = std::uint8_t(exponent);
  q[group * 32 + lane] = std::uint8_t(encode_fp8(value / scale8(exponent)));
}
__global__ void fp4_matvec(const std::uint8_t *x, const std::uint8_t *xs,
                           const std::uint8_t *w, const std::uint8_t *ws,
                           std::uint16_t *y, int M, int K) {
  int row = int(blockIdx.x) * 4 + int(threadIdx.x) / 32,
      lane = int(threadIdx.x) % 32;
  if (row >= M)
    return;
  float total = 0;
  constexpr float table[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int group = 0; group < K / 32; ++group) {
    int k = group * 32 + lane;
    unsigned code =
        (unsigned(w[std::size_t(row) * (K / 2) + k / 2]) >> (4 * (k & 1))) & 15;
    float weight = (code & 8) ? -table[code & 7] : table[code & 7];
    float partial = fp8(x[k]) * weight;
    for (int offset = 16; offset; offset /= 2)
      partial += __shfl_down(partial, offset, 32);
    if (lane == 0)
      total = fmaf(partial * scale8(xs[group]),
                   scale8(ws[std::size_t(row) * (K / 32) + group]), total);
  }
  if (lane == 0) {
    unsigned bits = __float_as_uint(total);
    bits += 0x7fff + ((bits >> 16) & 1);
    y[row] = std::uint16_t(bits >> 16);
  }
}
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
int main(int argc, char **argv) {
  try {
    if (argc != 2 && argc != 3)
      throw std::runtime_error(
          "usage: ds41-native-gpu-probe CATALOG [w1|w2|w3]");
    const std::string projection = argc == 3 ? argv[2] : "w1";
    if (projection != "w1" && projection != "w2" && projection != "w3")
      throw std::runtime_error("invalid projection");
    hipDeviceProp_t properties;
    HIP(hipGetDeviceProperties(&properties, 0));
    ds41::ExpertStore store(argv[1]);
    auto expert = store.load({ds41::ExpertFamily::main, 0, 0});
    std::span<const std::uint8_t> weights, scales;
    for (auto &part : expert->parts)
      if (part.projection == projection) {
        auto data = std::span(reinterpret_cast<const std::uint8_t *>(
                                  expert->data.data() + part.offset),
                              part.bytes);
        if (part.kind == "weight")
          weights = data;
        else
          scales = data;
      }
    const int M = projection == "w2" ? 5120 : 2304;
    const int K = projection == "w2" ? 2304 : 5120;
    if (weights.size() != std::size_t(M) * K / 2 ||
        scales.size() != std::size_t(M) * K / 32)
      throw std::runtime_error("unexpected native expert shape");
    for (auto s : scales)
      if (s == 255)
        throw std::runtime_error("invalid native weight scale");
    std::vector<std::uint16_t> input(K);
    unsigned random = 495;
    for (auto &value : input) {
      random = random * 1664525u + 1013904223u;
      value =
          ds41::native::float_to_bf16(float(int(random % 4097) - 2048) / 512);
    }
    auto reference = ds41::native::quantize_activations(input, 1, K);
    auto expected =
        ds41::native::reference_fp4_linear(reference, weights, scales, M);
    Device<std::uint16_t> dx(K), dy(M);
    Device<std::uint8_t> dq(K), ds(K / 32), dw(weights.size()),
        dws(scales.size());
    HIP(hipMemcpy(dx.ptr, input.data(), K * 2, hipMemcpyHostToDevice));
    HIP(hipMemcpy(dw.ptr, weights.data(), weights.size(),
                  hipMemcpyHostToDevice));
    HIP(hipMemcpy(dws.ptr, scales.data(), scales.size(),
                  hipMemcpyHostToDevice));
    auto quant = [&] {
      hipLaunchKernelGGL(activation_quant, dim3((K / 32 + 3) / 4), dim3(128), 0,
                         0, dx.ptr, dq.ptr, ds.ptr, K / 32);
      HIP(hipGetLastError());
    };
    auto gemv = [&] {
      hipLaunchKernelGGL(fp4_matvec, dim3((M + 3) / 4), dim3(128), 0, 0, dq.ptr,
                         ds.ptr, dw.ptr, dws.ptr, dy.ptr, M, K);
      HIP(hipGetLastError());
    };
    quant();
    gemv();
    HIP(hipDeviceSynchronize());
    std::vector<std::uint8_t> actual(K), actual_scale(K / 32);
    std::vector<std::uint16_t> output(M);
    HIP(hipMemcpy(actual.data(), dq.ptr, K, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(actual_scale.data(), ds.ptr, K / 32, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(output.data(), dy.ptr, M * 2, hipMemcpyDeviceToHost));
    if (actual != reference.values || actual_scale != reference.scales)
      throw std::runtime_error("GPU activation quantization differs from CPU");
    double error = 0, signal = 0, maxabs = 0;
    int exact = 0;
    for (int i = 0; i < M; ++i) {
      double got = ds41::native::bf16_to_float(output[i]),
             ref = ds41::native::bf16_to_float(expected[i]);
      if (!std::isfinite(got))
        throw std::runtime_error("nonfinite projection output");
      error += (got - ref) * (got - ref);
      signal += ref * ref;
      maxabs = std::max(maxabs, std::abs(got - ref));
      exact += output[i] == expected[i];
    }
    double nmse = error / std::max(signal, 1e-30);
    if (nmse > 1e-6)
      throw std::runtime_error("GPU FP4 projection error exceeds bound");
    float quant_ms = median(quant), gemv_ms = median(gemv);
    std::cout << "{\"status\":\"PASS\",\"arch\":\"" << properties.gcnArchName
              << "\",\"source_identity\":\"" << store.source_identity()
              << "\",\"expert_sha256\":\"" << expert->sha256
              << "\",\"projection\":\"" << projection << "\",\"M\":" << M
              << ",\"K\":" << K << ",\"activation_codes_exact\":" << K
              << ",\"activation_scales_exact\":" << K / 32
              << ",\"projection_outputs\":" << M
              << ",\"bf16_outputs_exact\":" << exact
              << ",\"output_nmse\":" << nmse
              << ",\"output_max_abs_error\":" << maxabs
              << ",\"activation_quant_median_ms\":" << quant_ms
              << ",\"packed_fp4_gemv_median_ms\":" << gemv_ms
              << ",\"samples\":31,\"scope\":\"Reference packed native FP4/FP8 "
                 "operator kernel, not tuned full model or inference TPS\"}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
