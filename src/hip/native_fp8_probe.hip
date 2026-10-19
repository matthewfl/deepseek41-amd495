#include "ds41/expert_store.hpp"
#include "ds41/native_formats.hpp"
#include "probe_util.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <hip/hip_runtime.h>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::runtime_error("usage: ds41-native-fp8-probe CATALOG");
    hipDeviceProp_t properties;
    HIP(hipGetDeviceProperties(&properties, 0));
    ds41::ExpertStore store(argv[1]);
    auto weight = store.read_tensor("layers.0.attn.wq_a.weight");
    auto scale = store.read_tensor("layers.0.attn.wq_a.scale");
    if (weight.dtype != "F8_E4M3" || weight.shape != "[1280, 5120]" ||
        scale.dtype != "F8_E8M0" || scale.shape != "[40, 160]")
      throw std::runtime_error("unexpected FP8 dense tensor metadata");
    auto weights =
        std::span(reinterpret_cast<const std::uint8_t *>(weight.data.data()),
                  weight.data.size());
    auto scales =
        std::span(reinterpret_cast<const std::uint8_t *>(scale.data.data()),
                  scale.data.size());
    const int M = 1280, K = 5120;
    std::vector<std::uint16_t> input(K);
    unsigned random = 495;
    for (auto &value : input) {
      random = random * 1664525u + 1013904223u;
      value =
          ds41::native::float_to_bf16(float(int(random % 4097) - 2048) / 512);
    }
    auto reference = ds41::native::quantize_activations(input, 1, K);
    auto expected =
        ds41::native::reference_fp8_linear(reference, weights, scales, M);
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
      hipLaunchKernelGGL(fp8_matvec, dim3((M + 3) / 4), dim3(128), 0, 0, dq.ptr,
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
      throw std::runtime_error("GPU FP8 projection error exceeds bound");
    float quant_ms = median(quant), gemv_ms = median(gemv);
    std::cout << "{\"status\":\"PASS\",\"arch\":\"" << properties.gcnArchName
              << "\",\"source_identity\":\"" << store.source_identity()
              << "\",\"weight_sha256\":\"" << weight.sha256
              << "\",\"projection\":\"layers.0.attn.wq_a\",\"M\":" << M
              << ",\"K\":" << K << ",\"activation_codes_exact\":" << K
              << ",\"activation_scales_exact\":" << K / 32
              << ",\"projection_outputs\":" << M
              << ",\"bf16_outputs_exact\":" << exact
              << ",\"output_nmse\":" << nmse
              << ",\"output_max_abs_error\":" << maxabs
              << ",\"activation_quant_median_ms\":" << quant_ms
              << ",\"native_fp8_gemv_median_ms\":" << gemv_ms
              << ",\"samples\":31,\"scope\":\"Reference native FP8 dense "
                 "operator kernel, not tuned full model or inference TPS\"}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
