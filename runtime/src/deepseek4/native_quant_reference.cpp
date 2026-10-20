// Reused independent scalar official-format oracle from ds41-adaptive-runtime.
#include "native_quant_reference.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace ds41::native {
namespace {
std::size_t product(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::invalid_argument("native shape overflow");
  return a * b;
}
} // namespace
float bf16_to_float(std::uint16_t bits) {
  return std::bit_cast<float>(std::uint32_t(bits) << 16);
}
std::uint16_t float_to_bf16(float value) {
  auto bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7fffffff) > 0x7f800000)
    return static_cast<std::uint16_t>((bits >> 16) | 0x40);
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<std::uint16_t>(bits >> 16);
}
float e4m3_to_float(std::uint8_t code) {
  const int magnitude = code & 127, exponent = magnitude >> 3,
            mantissa = magnitude & 7;
  if (magnitude == 127)
    return std::numeric_limits<float>::quiet_NaN();
  float value = exponent ? std::ldexp(float(8 + mantissa), exponent - 10)
                         : std::ldexp(float(mantissa), -9);
  return std::copysign(value, (code & 128) ? -1.0f : 1.0f);
}
std::uint8_t float_to_e4m3(float value) {
  if (!std::isfinite(value))
    throw std::invalid_argument("nonfinite FP8 quantization input");
  const unsigned sign = std::signbit(value) ? 128u : 0u;
  const float magnitude = std::min(std::abs(value), 448.0f);
  int low = 0, high = 126;
  while (low < high) {
    const int mid = (low + high) / 2;
    if (e4m3_to_float(static_cast<std::uint8_t>(mid)) < magnitude)
      low = mid + 1;
    else
      high = mid;
  }
  int selected = low;
  if (low > 0) {
    const float below =
        magnitude - e4m3_to_float(static_cast<std::uint8_t>(low - 1));
    const float above =
        e4m3_to_float(static_cast<std::uint8_t>(low)) - magnitude;
    if (below < above || (below == above && ((low - 1) & 1) == 0))
      selected = low - 1;
  }
  return static_cast<std::uint8_t>(sign | static_cast<unsigned>(selected));
}
float e8m0_to_float(std::uint8_t code) {
  if (code == 255)
    throw std::invalid_argument("invalid E8M0 scale");
  return std::ldexp(1.0f, int(code) - 127);
}
float e2m1_to_float(std::uint8_t code) {
  if (code > 15)
    throw std::invalid_argument("invalid FP4 nibble");
  constexpr std::array<float, 8> magnitude{0, .5f, 1, 1.5f, 2, 3, 4, 6};
  return std::copysign(magnitude[code & 7], (code & 8) ? -1.0f : 1.0f);
}
Activations quantize_activations(std::span<const std::uint16_t> input,
                                 std::size_t rows, std::size_t cols) {
  if (!rows || !cols || cols % 32 || input.size() != product(rows, cols))
    throw std::invalid_argument("invalid native activation shape");
  Activations result{rows, cols, std::vector<std::uint8_t>(input.size()),
                     std::vector<std::uint8_t>(input.size() / 32)};
  for (std::size_t group = 0; group < input.size() / 32; ++group) {
    float maximum = 1e-4f;
    for (std::size_t k = 0; k < 32; ++k) {
      const float value = bf16_to_float(input[group * 32 + k]);
      if (!std::isfinite(value))
        throw std::invalid_argument("nonfinite BF16 activation");
      maximum = std::max(maximum, std::abs(value));
    }
    const float scaled = maximum * (1.0f / 448.0f);
    const auto bits = std::bit_cast<std::uint32_t>(scaled);
    const unsigned exponent = ((bits >> 23) & 255u) + ((bits & 0x7fffffu) != 0);
    if (exponent >= 255)
      throw std::invalid_argument("activation scale overflow");
    result.scales[group] = static_cast<std::uint8_t>(exponent);
    const float scale = e8m0_to_float(result.scales[group]);
    for (std::size_t k = 0; k < 32; ++k)
      result.values[group * 32 + k] =
          float_to_e4m3(bf16_to_float(input[group * 32 + k]) / scale);
  }
  return result;
}
std::vector<std::uint16_t> reference_fp4_linear(
    const Activations &input, std::span<const std::uint8_t> weights,
    std::span<const std::uint8_t> scales, std::size_t outputs) {
  if (!input.rows || !input.cols || input.cols % 32 || !outputs ||
      input.values.size() != product(input.rows, input.cols) ||
      input.scales.size() != input.values.size() / 32 ||
      weights.size() != product(outputs, input.cols / 2) ||
      scales.size() != product(outputs, input.cols / 32))
    throw std::invalid_argument("invalid native FP4 linear shape");
  std::vector<std::uint16_t> result(product(input.rows, outputs));
  for (std::size_t row = 0; row < input.rows; ++row)
    for (std::size_t out = 0; out < outputs; ++out) {
      float total = 0;
      for (std::size_t group = 0; group < input.cols / 32; ++group) {
        float partial = 0;
        for (std::size_t lane = 0; lane < 32; ++lane) {
          const std::size_t k = group * 32 + lane;
          const auto code = weights[out * (input.cols / 2) + k / 2];
          const float a = e4m3_to_float(input.values[row * input.cols + k]);
          if (!std::isfinite(a))
            throw std::invalid_argument("invalid FP8 activation code");
          const auto w =
              static_cast<std::uint8_t>((code >> (4 * (k % 2))) & 15);
          partial = std::fma(a, e2m1_to_float(w), partial);
        }
        const float as =
            e8m0_to_float(input.scales[row * (input.cols / 32) + group]);
        const float ws = e8m0_to_float(scales[out * (input.cols / 32) + group]);
        total = std::fma(partial * as, ws, total);
      }
      result[row * outputs + out] = float_to_bf16(total);
    }
  return result;
}
std::vector<std::uint16_t> reference_fp8_linear(
    const Activations &input, std::span<const std::uint8_t> weights,
    std::span<const std::uint8_t> scales, std::size_t outputs) {
  if (!input.rows || !input.cols || input.cols % 32 || !outputs ||
      input.values.size() != product(input.rows, input.cols) ||
      input.scales.size() != input.values.size() / 32 ||
      weights.size() != product(outputs, input.cols) ||
      scales.size() !=
          product(outputs / 32 + (outputs % 32 != 0), input.cols / 32))
    throw std::invalid_argument("invalid native FP8 linear shape");
  std::vector<std::uint16_t> result(product(input.rows, outputs));
  for (std::size_t row = 0; row < input.rows; ++row)
    for (std::size_t out = 0; out < outputs; ++out) {
      float total = 0;
      for (std::size_t group = 0; group < input.cols / 32; ++group) {
        float partial = 0;
        for (std::size_t lane = 0; lane < 32; ++lane) {
          auto k = group * 32 + lane;
          float a = e4m3_to_float(input.values[row * input.cols + k]);
          float w = e4m3_to_float(weights[out * input.cols + k]);
          if (!std::isfinite(a) || !std::isfinite(w))
            throw std::invalid_argument("invalid FP8 code");
          partial = std::fma(a, w, partial);
        }
        total = std::fma(
            partial *
                e8m0_to_float(input.scales[row * (input.cols / 32) + group]),
            e8m0_to_float(scales[(out / 32) * (input.cols / 32) + group]),
            total);
      }
      result[row * outputs + out] = float_to_bf16(total);
    }
  return result;
}
std::vector<std::uint16_t>
reference_swiglu(std::span<const std::uint16_t> gate,
                 std::span<const std::uint16_t> up, std::size_t rows,
                 std::size_t hidden, std::span<const float> routing_weights,
                 float limit) {
  if (!rows || !hidden || gate.size() != product(rows, hidden) ||
      up.size() != gate.size() || routing_weights.size() != rows ||
      !std::isfinite(limit) || limit < 0)
    throw std::invalid_argument("invalid SwiGLU shape/limit");
  for (float weight : routing_weights)
    if (!std::isfinite(weight) || weight < 0)
      throw std::invalid_argument("invalid routing weight");
  std::vector<std::uint16_t> output(gate.size());
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t column = 0; column < hidden; ++column) {
      const auto i = row * hidden + column;
      float g = bf16_to_float(gate[i]), u = bf16_to_float(up[i]);
      if (!std::isfinite(g) || !std::isfinite(u))
        throw std::invalid_argument("nonfinite SwiGLU input");
      if (limit > 0) {
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
      }
      float value = g / (1.0f + std::exp(-g));
      value *= u;
      value *= routing_weights[row];
      output[i] = float_to_bf16(value);
    }
  return output;
}
} // namespace ds41::native
