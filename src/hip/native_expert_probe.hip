#include "ds41/expert_cache.hpp"
#include "ds41/native_formats.hpp"
#include "probe_util.cuh"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace ds41;
using namespace ds41::native;
int main(int argc, char **argv) {
  try {
    if (argc != 2 && argc != 3)
      throw std::runtime_error(
          "usage: ds41-native-expert-probe CATALOG [FIXTURE_DIRECTORY]");
    ExpertStore store(argv[1]);
    ExpertCache cache(store.source_identity(), 18800640, 1,
                      [&](const RepresentationKey &key, std::stop_token stop) {
                        return store.load(key.expert, stop);
                      });
    RepresentationKey key{
        {ExpertFamily::main, 0, 0}, "e2m1_ue8m0_block32", "official"};
    auto lease = cache.request(key, 18800640).get();
    std::array keys{key};
    if (!cache.publish(keys))
      throw std::runtime_error("publication failed");
    std::array ids{key.expert};
    auto snapshot = cache.snapshot(ids);
    const auto &blob = snapshot.experts.at(key.expert)->blob();
    struct Matrix {
      std::span<const std::uint8_t> weights, scales;
      Device<std::uint8_t> w, s;
      Matrix(const ExpertBlob &blob, const std::string &projection)
          : w(2304 * 5120 / 2), s(2304 * 5120 / 32) {
        for (auto &part : blob.parts)
          if (part.projection == projection) {
            auto bytes = std::span(reinterpret_cast<const std::uint8_t *>(
                                       blob.data.data() + part.offset),
                                   part.bytes);
            if (part.kind == "weight")
              weights = bytes;
            else
              scales = bytes;
          }
        if (weights.size() != 2304 * 5120 / 2 ||
            scales.size() != 2304 * 5120 / 32)
          throw std::runtime_error("unexpected expert shape");
        HIP(hipMemcpy(w.ptr, weights.data(), weights.size(),
                      hipMemcpyHostToDevice));
        HIP(hipMemcpy(s.ptr, scales.data(), scales.size(),
                      hipMemcpyHostToDevice));
      }
    } gate(blob, "w1"), up(blob, "w3"), down(blob, "w2");
    std::vector<std::uint16_t> input(5120);
    unsigned random = 495;
    for (auto &v : input) {
      random = random * 1664525u + 1013904223u;
      v = float_to_bf16(float(int(random % 4097) - 2048) / 512);
    }
    auto dump = [&](const std::string &name,
                    const std::vector<std::uint16_t> &data) {
      if (argc != 3)
        return;
      std::filesystem::create_directories(argv[2]);
      std::ofstream out(std::filesystem::path(argv[2]) / name,
                        std::ios::binary);
      out.write(reinterpret_cast<const char *>(data.data()),
                data.size() * sizeof(std::uint16_t));
      if (!out)
        throw std::runtime_error("expert fixture write failed");
    };
    dump("input.bf16", input);
    auto x = quantize_activations(input, 1, 5120);
    auto g = reference_fp4_linear(x, gate.weights, gate.scales, 2304);
    auto u = reference_fp4_linear(x, up.weights, up.scales, 2304);
    Device<std::uint16_t> dx(5120), dg(2304), du(2304), dh(2304), dy(5120);
    Device<std::uint8_t> qx(5120), sx(160), qh(2304), sh(72);
    HIP(hipMemcpy(dx.ptr, input.data(), input.size() * 2,
                  hipMemcpyHostToDevice));
    auto quant = [](auto *in, auto *out, auto *scales, int size) {
      hipLaunchKernelGGL(activation_quant, dim3((size / 32 + 3) / 4), dim3(128),
                         0, 0, in, out, scales, size / 32);
      HIP(hipGetLastError());
    };
    auto gemv = [](auto *q, auto *s, Matrix &m, auto *out, int rows, int cols) {
      hipLaunchKernelGGL(fp4_matvec, dim3((rows + 3) / 4), dim3(128), 0, 0, q,
                         s, m.w.ptr, m.s.ptr, out, rows, cols);
      HIP(hipGetLastError());
    };
    auto check = []<class T>(const std::vector<T> &expected, T *device,
                             const char *name) {
      std::vector<T> actual(expected.size());
      HIP(hipMemcpy(actual.data(), device, actual.size() * sizeof(T),
                    hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < actual.size(); ++i)
        if (actual[i] != expected[i])
          throw std::runtime_error(std::string(name) + " mismatch at " +
                                   std::to_string(i) + " got " +
                                   std::to_string(actual[i]) + " expected " +
                                   std::to_string(expected[i]));
    };
    std::cout << "{\"source_identity\":\"" << store.source_identity()
              << "\",\"expert_sha256\":\"" << blob.sha256 << "\",\"routes\":[";
    bool first = true;
    int route_index = 0;
    for (float route : {0.0f, 0.125f, 1.5f}) {
      std::array routing{route};
      auto hidden = reference_swiglu(g, u, 1, 2304, routing);
      auto h = quantize_activations(hidden, 1, 2304);
      auto expected = reference_fp4_linear(h, down.weights, down.scales, 5120);
      auto execute = [&] {
        quant(dx.ptr, qx.ptr, sx.ptr, 5120);
        gemv(qx.ptr, sx.ptr, gate, dg.ptr, 2304, 5120);
        gemv(qx.ptr, sx.ptr, up, du.ptr, 2304, 5120);
        hipLaunchKernelGGL(swiglu, dim3(18), dim3(128), 0, 0, dg.ptr, du.ptr,
                           dh.ptr, 2304, route, 10.0f);
        HIP(hipGetLastError());
        quant(dh.ptr, qh.ptr, sh.ptr, 2304);
        gemv(qh.ptr, sh.ptr, down, dy.ptr, 5120, 2304);
      };
      execute();
      HIP(hipDeviceSynchronize());
      check(x.values, qx.ptr, "input FP8");
      check(x.scales, sx.ptr, "input scales");
      check(g, dg.ptr, "gate");
      check(u, du.ptr, "up");
      check(hidden, dh.ptr, "SwiGLU");
      check(h.values, qh.ptr, "hidden FP8");
      check(h.scales, sh.ptr, "hidden scales");
      check(expected, dy.ptr, "down");
      dump("output-" + std::to_string(route_index++) + ".bf16", expected);
      float ms = median(execute);
      if (!first)
        std::cout << ',';
      first = false;
      std::cout << "{\"routing_weight\":" << route
                << ",\"all_intermediates_bit_exact\":true,\"output_elements\":"
                   "5120,\"complete_expert_median_ms\":"
                << ms << '}';
    }
    HIP(hipDeviceSynchronize()); // Snapshot/lease outlive every GPU use.
    std::cout
        << "],\"status\":\"PASS\",\"scope\":\"Single-token reference expert, "
           "GPU-resident weights; excludes IO/upload; CPU payload and GPU "
           "staging coexist; not integrated model TPS\"}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
