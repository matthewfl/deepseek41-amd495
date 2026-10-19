#include "ds41/native_formats.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace ds41::native;
template <class T>
void write(const std::filesystem::path &path, const std::vector<T> &data) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char *>(data.data()),
          static_cast<std::streamsize>(data.size() * sizeof(T)));
  if (!f)
    throw std::runtime_error("fixture write failed");
}
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::runtime_error("usage: ds41-native-fixture OUTPUT_DIRECTORY");
    std::filesystem::path root = argv[1];
    std::filesystem::create_directories(root);
    constexpr std::size_t R = 7, K = 96, O = 19;
    std::vector<std::uint16_t> x(R * K);
    std::uint32_t random = 495;
    for (auto &b : x) {
      random = random * 1664525u + 1013904223u;
      b = float_to_bf16(float(int(random % 2001) - 1000) / 256);
    }
    for (std::size_t k = 0; k < K; ++k)
      x[k] = 0;
    auto q = quantize_activations(x, R, K);
    std::vector<std::uint8_t> weights(O * K / 2), scales(O * K / 32);
    for (auto &b : weights) {
      random = random * 1664525u + 1013904223u;
      b = static_cast<std::uint8_t>(random >> 16);
    }
    for (std::size_t i = 0; i < scales.size(); ++i)
      scales[i] = static_cast<std::uint8_t>(124 + i % 7);
    auto y = reference_fp4_linear(q, weights, scales, O);
    constexpr std::size_t D = 35;
    std::vector<std::uint8_t> dense(D * K),
        dense_scales(((D + 31) / 32) * (K / 32));
    for (auto &b : dense) {
      random = random * 1664525u + 1013904223u;
      b = static_cast<std::uint8_t>((random % 101) | ((random >> 24) & 128));
    }
    for (std::size_t i = 0; i < dense_scales.size(); ++i)
      dense_scales[i] = static_cast<std::uint8_t>(123 + i % 7);
    auto dense_y = reference_fp8_linear(q, dense, dense_scales, D);
    write(root / "dense_weights.fp8", dense);
    write(root / "dense_scales.e8m0", dense_scales);
    write(root / "dense_output.bf16", dense_y);
    std::vector<float> midpoint;
    for (int code = 0; code < 126; ++code) {
      float a = e4m3_to_float(static_cast<std::uint8_t>(code)),
            b = e4m3_to_float(static_cast<std::uint8_t>(code + 1));
      midpoint.push_back((a + b) * .5f);
      midpoint.push_back(-(a + b) * .5f);
    }
    std::vector<std::uint8_t> rounded;
    for (float f : midpoint)
      rounded.push_back(float_to_e4m3(f));
    write(root / "input.bf16", x);
    write(root / "activations.fp8", q.values);
    write(root / "activation_scales.e8m0", q.scales);
    write(root / "weights.fp4", weights);
    write(root / "weight_scales.e8m0", scales);
    write(root / "output.bf16", y);
    write(root / "midpoints.f32", midpoint);
    write(root / "rounded.fp8", rounded);
    std::cout << "{\"rows\":7,\"inputs\":96,\"outputs\":19,\"rounding_cases\":"
              << rounded.size() << "}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
