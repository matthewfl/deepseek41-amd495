#pragma once
#include "native_kernels.cuh"
// MXFP4 x Q8 integer-dot candidate, following ggml's vec_dot_mxfp4_q8_1
// strategy. Retains official adjacent-nibble FP4/E8M0 weights; uses F32 Q8
// activation scales instead of ggml block_q8_1's half scale. Activation
// precision and reduction order differ from the native FP8 reference.
// See third_party/licenses/ggml-MIT.txt and third_party/ggml-mxfp4.json.
namespace ds41::gpu {
__global__ void q8_activation(const std::uint16_t *x, std::int8_t *q,
                              float *scales, int groups) {
  const int group = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
  const int lane = int(threadIdx.x) % 32;
  if (group >= groups)
    return;
  const float value = __uint_as_float(unsigned(x[group * 32 + lane]) << 16);
  float maximum = fabsf(value);
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
  const float scale = maximum > 0 ? maximum / 127.0f : 1.0f;
  if (lane == 0)
    scales[group] = scale;
  q[group * 32 + lane] = std::int8_t(__float2int_rn(value / scale));
}
__device__ unsigned fp4_integer(unsigned code) {
  const unsigned m = code & 7;
  const int magnitude = m < 2 ? m : (2 + (m & 1)) << ((m >> 1) - 1);
  return unsigned((code & 8) ? -magnitude : magnitude) & 255;
}
__global__ void mxfp4_q8_matvec(const std::int8_t *x, const float *xs,
                                const std::uint8_t *w, const std::uint8_t *ws,
                                std::uint16_t *y, int M, int K) {
  const int row = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
  const int lane = int(threadIdx.x) % 32;
  if (row >= M)
    return;
  const auto token = std::size_t(blockIdx.y);
  const int groups = K / 32, local = lane % 8;
  float total = 0;
  for (int first = 0; first < groups; first += 4) {
    const int group = first + lane / 8;
    int dot = 0;
    if (group < groups) {
      const int k = group * 32 + local * 4;
      const unsigned packed =
          w[std::size_t(row) * (K / 2) + k / 2] |
          (unsigned(w[std::size_t(row) * (K / 2) + k / 2 + 1]) << 8);
      unsigned decoded = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        decoded |= fp4_integer((packed >> (4 * i)) & 15) << (8 * i);
      const int activation = *reinterpret_cast<const int *>(x + token * K + k);
      dot = __builtin_amdgcn_sudot4(true, int(decoded), true, activation, 0,
                                    false);
    }
    for (int offset = 4; offset; offset /= 2)
      dot += __shfl_down(dot, offset, 8);
    if (local == 0 && group < groups)
      total = fmaf(float(dot) * (xs[token * groups + group] * 0.5f),
                   scale8(ws[std::size_t(row) * groups + group]), total);
  }
  for (int offset = 16; offset; offset /= 2)
    total += __shfl_down(total, offset, 32);
  if (lane == 0) {
    unsigned bits = __float_as_uint(total);
    bits += 0x7fff + ((bits >> 16) & 1);
    y[token * M + row] = std::uint16_t(bits >> 16);
  }
}
} // namespace ds41::gpu
