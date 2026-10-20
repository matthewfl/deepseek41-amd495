#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
namespace ds41::native {
float bf16_to_float(std::uint16_t bits);
std::uint16_t float_to_bf16(float value);
float e4m3_to_float(std::uint8_t code);
std::uint8_t
float_to_e4m3(float value); // finite input, saturating, round to nearest even
float e8m0_to_float(std::uint8_t code); // 255 is invalid/NaN and rejected
float e2m1_to_float(std::uint8_t nibble);
struct Activations {
  std::size_t rows{}, cols{};
  std::vector<std::uint8_t> values,
      scales; // one E8M0 scale per row/per32 input values
};
Activations quantize_activations(std::span<const std::uint16_t> bf16,
                                 std::size_t rows, std::size_t cols);
// Independent scalar operation oracle. FP8 activations x native FP4 codes;
// per32 F32 reductions/scales and BF16 outputs. A GPU reduction need not be
// bit-identical; compare numerical error and exact storage/quantization
// separately.
std::vector<std::uint16_t> reference_fp4_linear(
    const Activations &input, std::span<const std::uint8_t> packed_weights,
    std::span<const std::uint8_t> weight_scales, std::size_t outputs);
// Dense checkpoint FP8 matrices use one scale per 32x32 weight tile.
std::vector<std::uint16_t> reference_fp8_linear(
    const Activations &input, std::span<const std::uint8_t> weights,
    std::span<const std::uint8_t> weight_scales, std::size_t outputs);
// Gate/up are BF16 projection outputs. Preserve official F32 clamp/SiLU,
// routing multiply, then BF16 conversion before the down activation quantizer.
std::vector<std::uint16_t>
reference_swiglu(std::span<const std::uint16_t> gate,
                 std::span<const std::uint16_t> up, std::size_t rows,
                 std::size_t hidden, std::span<const float> routing_weights,
                 float limit = 10.0f);
} // namespace ds41::native
