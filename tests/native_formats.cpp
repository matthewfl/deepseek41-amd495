#include "ds41/native_formats.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x))                                                                  \
      throw std::runtime_error("CHECK failed: " #x);                           \
  } while (0)
using namespace ds41::native;
template <class F> void throws(F &&f) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception &) {
    caught = true;
  }
  CHECK(caught);
}
int main() {
  try {
    for (int i = 0; i < 65536; ++i) {
      auto b = static_cast<std::uint16_t>(i);
      float f = bf16_to_float(b);
      if (!std::isnan(f))
        CHECK(float_to_bf16(f) == b);
    }
    for (int i = 0; i < 256; ++i) {
      auto b = static_cast<std::uint8_t>(i);
      float f = e4m3_to_float(b);
      if ((i & 127) == 127)
        CHECK(std::isnan(f));
      else
        CHECK(float_to_e4m3(f) == b);
    }
    for (int i = 0; i < 126; ++i) {
      float a = e4m3_to_float(static_cast<std::uint8_t>(i)),
            b = e4m3_to_float(static_cast<std::uint8_t>(i + 1));
      float mid = (a + b) * .5f;
      CHECK(float_to_e4m3(mid) == ((i & 1) ? i + 1 : i));
      CHECK((float_to_e4m3(-mid) & 127) == ((i & 1) ? i + 1 : i));
    }
    CHECK(e8m0_to_float(127) == 1);
    CHECK(e8m0_to_float(0) == std::ldexp(1.0f, -127));
    throws([] { e8m0_to_float(255); });
    constexpr std::array<float, 8> expected{0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int i = 0; i < 16; ++i)
      CHECK(e2m1_to_float(static_cast<std::uint8_t>(i)) ==
            ((i & 8) ? -expected[i & 7] : expected[i & 7]));
    throws([] { e2m1_to_float(16); });
    throws([] { float_to_e4m3(INFINITY); });
    std::vector<std::uint16_t> x(64, float_to_bf16(1));
    auto quant = quantize_activations(x, 1, 64);
    CHECK(quant.scales[0] == 119);
    CHECK(e4m3_to_float(quant.values[0]) * e8m0_to_float(quant.scales[0]) == 1);
    std::vector<std::uint8_t> weights(32, 0x22), scales(2, 127);
    auto y = reference_fp4_linear(quant, weights, scales, 1);
    CHECK(bf16_to_float(y[0]) == 64);
    weights.assign(32, 0xa2);
    y = reference_fp4_linear(quant, weights, scales, 1);
    CHECK(bf16_to_float(y[0]) == 0);
    x.assign(64, 0);
    quant = quantize_activations(x, 1, 64);
    CHECK(quant.scales[0] == 105);
    for (auto q : quant.values)
      CHECK(q == 0);
    x[3] = 0x7fc0;
    throws([&] { quantize_activations(x, 1, 64); });
    throws([&] { quantize_activations(x, 1, 63); });
    std::vector<std::uint16_t> dense_x(64, float_to_bf16(1));
    auto dense_a = quantize_activations(dense_x, 1, 64);
    std::vector<std::uint8_t> dense_w(33 * 64, float_to_e4m3(1));
    std::vector<std::uint8_t> dense_s(4, 127);
    dense_s[2] = 128;
    dense_s[3] = 128;
    auto dense_y = reference_fp8_linear(dense_a, dense_w, dense_s, 33);
    CHECK(bf16_to_float(dense_y[0]) == 64);
    CHECK(bf16_to_float(dense_y[32]) == 128);
    dense_s.pop_back();
    throws([&] { reference_fp8_linear(dense_a, dense_w, dense_s, 33); });
    dense_s.push_back(255);
    throws([&] { reference_fp8_linear(dense_a, dense_w, dense_s, 33); });
    dense_s.back() = 127;
    dense_w[0] = 127;
    throws([&] { reference_fp8_linear(dense_a, dense_w, dense_s, 33); });
    std::array<std::uint16_t, 2> gate{float_to_bf16(20), float_to_bf16(-2)};
    std::array<std::uint16_t, 2> up{float_to_bf16(30), float_to_bf16(-3)};
    std::array<float, 1> routing{0};
    auto hidden = reference_swiglu(gate, up, 1, 2, routing);
    CHECK(bf16_to_float(hidden[0]) == 0);
    CHECK(bf16_to_float(hidden[1]) == 0);
    routing[0] = .125f;
    hidden = reference_swiglu(gate, up, 1, 2, routing);
    CHECK(hidden[0] ==
          float_to_bf16((10.0f / (1 + std::exp(-10.0f))) * 10 * .125f));
    throws([&] { reference_swiglu(gate, up, 2, 2, routing); });
    throws([&] { reference_swiglu(gate, up, 1, 2, routing, -1); });
    routing[0] = -1;
    throws([&] { reference_swiglu(gate, up, 1, 2, routing); });
    routing[0] = NAN;
    throws([&] { reference_swiglu(gate, up, 1, 2, routing); });
    routing[0] = 1;
    gate[0] = 0x7fc0;
    throws([&] { reference_swiglu(gate, up, 1, 2, routing); });
    std::cout << "PASS: BF16 round trips, exhaustive FP8 codes and halfway "
                 "ties, FP4 values, scale range, activation blocks and scalar "
                 "expert projections\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
