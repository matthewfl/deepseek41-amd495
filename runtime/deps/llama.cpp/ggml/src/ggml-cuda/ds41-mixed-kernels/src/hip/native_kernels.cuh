#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>
#include <type_traits>
namespace ds41::gpu {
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
  const std::size_t token = blockIdx.y;
  x += token * K;
  xs += token * (K / 32);
  y += token * M;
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

__global__ void fp8_matvec(const std::uint8_t *x, const std::uint8_t *xs,
                           const std::uint8_t *w, const std::uint8_t *ws,
                           std::uint16_t *y, int M, int K) {
  int row = int(blockIdx.x) * 4 + int(threadIdx.x) / 32,
      lane = int(threadIdx.x) % 32;
  if (row >= M)
    return;
  const std::size_t token = blockIdx.y;
  x += token * K;
  xs += token * (K / 32);
  y += token * M;
  float total = 0;
  for (int group = 0; group < K / 32; ++group) {
    int k = group * 32 + lane;
    float partial = fp8(x[k]) * fp8(w[std::size_t(row) * K + k]);
    for (int offset = 16; offset; offset /= 2)
      partial += __shfl_down(partial, offset, 32);
    if (lane == 0)
      total = fmaf(partial * scale8(xs[group]),
                   scale8(ws[std::size_t(row / 32) * (K / 32) + group]), total);
  }
  if (lane == 0) {
    unsigned bits = __float_as_uint(total);
    bits += 0x7fff + ((bits >> 16) & 1);
    y[row] = std::uint16_t(bits >> 16);
  }
}

// ROCMFP2S: 32 codes in eight bytes followed by two signed UE4M3
// half-block scales. This is distinct from the official E2M1/E8M0 format.
__global__ void fp2_matvec(const std::uint8_t *x, const std::uint8_t *xs,
                           const std::uint8_t *w, std::uint16_t *y, int M,
                           int K) {
  const int row = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
  const int lane = int(threadIdx.x) % 32;
  if (row >= M)
    return;
  const auto token = std::size_t(blockIdx.y);
  const int groups = K / 32;
  float total = 0;
  for (int group = 0; group < groups; ++group) {
    const auto block = (std::size_t(row) * groups + group) * 10;
    const unsigned code = (w[block + lane / 4] >> (2 * (lane % 4))) & 3;
    const unsigned meta = w[block + 8 + (lane >= 16)];
    float scale = fp8(meta & 127) * 0.5f;
    if (meta & 128)
      scale = -scale;
    const float weight = float(int(code) - 1) * scale;
    float partial = fp8(x[token * K + group * 32 + lane]) * weight;
    for (int offset = 16; offset; offset /= 2)
      partial += __shfl_down(partial, offset, 32);
    if (lane == 0)
      total = fmaf(partial, scale8(xs[token * groups + group]), total);
  }
  if (lane == 0) {
    unsigned bits = __float_as_uint(total);
    bits += 0x7fff + ((bits >> 16) & 1);
    y[token * M + row] = std::uint16_t(bits >> 16);
  }
}

// Candidate register tiling: keep four independent dot reductions in flight.
// Unlike grouped_matvec this adds neither warps per row nor LDS scratch. The
// reduction tree within each group and ascending-group FMA order are unchanged.
template <int Bits, int Tile, bool BitDecode = false>
__global__ void tiled_matvec(const std::uint8_t *x, const std::uint8_t *xs,
                             const std::uint8_t *w, const std::uint8_t *ws,
                             std::uint16_t *y, int M, int K) {
  const int row = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
  const int lane = int(threadIdx.x) % 32;
  if (row >= M)
    return;
  const auto token = std::size_t(blockIdx.y);
  const int groups = K / 32;
  float total = 0;
  constexpr float table[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int base = 0; base < groups; base += Tile) {
    float partial[Tile];
#pragma unroll
    for (int item = 0; item < Tile; ++item) {
      const int group = base + item;
      float weight = 0, activation = 0;
      if (group < groups) {
        const int k = group * 32 + lane;
        activation = fp8(x[token * K + k]);
        if constexpr (Bits == 4) {
          const unsigned code =
              (w[std::size_t(row) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
          if constexpr (BitDecode) {
            const unsigned magnitude = code & 7;
            const unsigned small = magnitude * 0x3f000000u;
            const unsigned normal =
                (((magnitude >> 1) + 126) << 23) | ((magnitude & 1) << 22);
            weight = __uint_as_float(((code & 8) << 28) |
                                     (magnitude < 2 ? small : normal));
          } else
            weight = (code & 8) ? -table[code & 7] : table[code & 7];
        } else
          weight = fp8(w[std::size_t(row) * K + k]);
      }
      partial[item] = activation * weight;
    }
#pragma unroll
    for (int offset = 16; offset; offset /= 2) {
#pragma unroll
      for (int item = 0; item < Tile; ++item)
        partial[item] += __shfl_down(partial[item], offset, 32);
    }
    if (lane == 0) {
#pragma unroll
      for (int item = 0; item < Tile; ++item) {
        const int group = base + item;
        if (group < groups)
          total = fmaf(
              partial[item] * scale8(xs[token * groups + group]),
              scale8(
                  ws[std::size_t(Bits == 4 ? row : row / 32) * groups + group]),
              total);
      }
    }
  }
  if (lane == 0) {
    unsigned bits = __float_as_uint(total);
    bits += 0x7fff + ((bits >> 16) & 1);
    y[token * M + row] = std::uint16_t(bits >> 16);
  }
}

// Parallelize independent 32-value groups while retaining the reference's
// lane reduction tree and ascending group FMA accumulation order.
// Candidate only: explicit ABI entry point, not the default dispatch.
template <int Bits>
__global__ void grouped_matvec(const std::uint8_t *x, const std::uint8_t *xs,
                               const std::uint8_t *w, const std::uint8_t *ws,
                               std::uint16_t *y, int M, int K) {
  const int row = blockIdx.x, lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32, groups = K / 32;
  const auto token = std::size_t(blockIdx.y);
  __shared__ float partials[256];
  constexpr float table[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int group = warp; group < groups; group += 4) {
    const int k = group * 32 + lane;
    float weight;
    if constexpr (Bits == 4) {
      unsigned code =
          (unsigned(w[std::size_t(row) * (K / 2) + k / 2]) >> (4 * (k & 1))) &
          15;
      weight = (code & 8) ? -table[code & 7] : table[code & 7];
    } else {
      weight = fp8(w[std::size_t(row) * K + k]);
    }
    float partial = fp8(x[token * K + k]) * weight;
    for (int offset = 16; offset; offset /= 2)
      partial += __shfl_down(partial, offset, 32);
    if (lane == 0)
      partials[group] = partial * scale8(xs[token * groups + group]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0;
    for (int group = 0; group < groups; ++group)
      total = fmaf(
          partials[group],
          scale8(ws[std::size_t(Bits == 4 ? row : row / 32) * groups + group]),
          total);
    unsigned bits = __float_as_uint(total);
    bits += 0x7fff + ((bits >> 16) & 1);
    y[token * M + row] = std::uint16_t(bits >> 16);
  }
}

__device__ inline float as_float(float x) { return x; }
__device__ inline float as_float(std::uint16_t x) {
  return __uint_as_float(unsigned(x) << 16);
}
template <class Input, class Output, class Weight = std::uint16_t>
__global__ void bf16_linear(const Input *x, const Weight *w, Output *y, int M,
                            int K) {
  int row = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
  int lane = int(threadIdx.x) % 32;
  if (row >= M)
    return;
  const auto token = std::size_t(blockIdx.y);
  float total = 0;
  for (int k = lane; k < K; k += 32)
    total = fmaf(as_float(x[token * K + k]),
                 as_float(w[std::size_t(row) * K + k]), total);
  for (int offset = 16; offset; offset /= 2)
    total += __shfl_down(total, offset, 32);
  if (lane == 0) {
    if constexpr (std::is_same_v<Output, float>)
      y[token * M + row] = total;
    else {
      unsigned bits = __float_as_uint(total);
      bits += 0x7fff + ((bits >> 16) & 1);
      y[token * M + row] = std::uint16_t(bits >> 16);
    }
  }
}

__global__ void swiglu(const std::uint16_t *gate, const std::uint16_t *up,
                       std::uint16_t *hidden, int size, float routing,
                       float limit) {
  const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (i >= size)
    return;
  float g = __uint_as_float(unsigned(gate[i]) << 16),
        u = __uint_as_float(unsigned(up[i]) << 16);
  if (limit > 0) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(u, limit));
  }
  float value = g / (1.0f + expf(-g));
  value *= u;
  value *= routing;
  unsigned bits = __float_as_uint(value);
  bits += 0x7fff + ((bits >> 16) & 1);
  hidden[i] = std::uint16_t(bits >> 16);
}
} // namespace ds41::gpu

namespace ds41::gpu {
// Four eight-lane groups per wave, with four strided products per lane.
// The local (0+16)+(8+24) and subsequent width-eight reduction reproduce
// the original width-32 tree exactly. Lane zero retains ascending-group FMA.
// Unlike grouped_matvec this needs neither additional waves nor LDS per row.
__device__ unsigned fp8_half_bits(unsigned code) {
  const unsigned sign = (code & 128) << 8, magnitude = code & 127;
  if (magnitude == 127)
    return sign | 0x7e00;
  if (magnitude >= 8)
    return sign | (((magnitude >> 3) + 8) << 10) | ((magnitude & 7) << 7);
  constexpr unsigned subnormal[8] = {0,      0x1800, 0x1c00, 0x1e00,
                                     0x2000, 0x2100, 0x2200, 0x2300};
  return sign | subnormal[magnitude];
}
__device__ unsigned fp4_half_bits(unsigned code) {
  const unsigned magnitude = code & 7;
  return ((code & 8) << 12) | (magnitude < 2 ? magnitude * 0x3800
                                             : (((magnitude >> 1) + 14) << 10) |
                                                   ((magnitude & 1) << 9));
}
template <int Bits, bool Dot2 = false>
__global__ void subgroup_matvec(const std::uint8_t *x, const std::uint8_t *xs,
                                const std::uint8_t *w, const std::uint8_t *ws,
                                std::uint16_t *y, int M, int K) {
  const int row = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
  const int lane = int(threadIdx.x) % 32;
  if (row >= M)
    return;
  const auto token = std::size_t(blockIdx.y);
  const int groups = K / 32, local = lane % 8;
  constexpr float table[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  float total = 0;
  for (int first = 0; first < groups; first += 4) {
    const int group = first + lane / 8;
    float products[4] = {};
    unsigned ah[4] = {}, bh[4] = {};
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      if (group < groups) {
        const int k = group * 32 + local + item * 8;
        float weight;
        if constexpr (Bits == 4) {
          const unsigned code =
              (w[std::size_t(row) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
          weight = (code & 8) ? -table[code & 7] : table[code & 7];
          if constexpr (Dot2)
            bh[item] = fp4_half_bits(code);
        } else {
          weight = fp8(w[std::size_t(row) * K + k]);
          if constexpr (Dot2)
            bh[item] = fp8_half_bits(w[std::size_t(row) * K + k]);
        }
        if constexpr (Dot2)
          ah[item] = fp8_half_bits(x[token * K + k]);
        else
          products[item] = fp8(x[token * K + k]) * weight;
      }
    }
    float partial = (products[0] + products[2]) + (products[1] + products[3]);
    if constexpr (Dot2) {
      const unsigned a0 = ah[0] | (ah[2] << 16), a1 = ah[1] | (ah[3] << 16);
      const unsigned b0 = bh[0] | (bh[2] << 16), b1 = bh[1] | (bh[3] << 16);
      float first_pair = 0, second_pair = 0;
      // Instruction form follows ggml common.cuh; see retained MIT notice
      // and source hashes in third_party/ggml-mxfp4.json.
      asm volatile("v_dot2_f32_f16 %0, %1, %2, %0"
                   : "+v"(first_pair)
                   : "v"(a0), "v"(b0));
      asm volatile("v_dot2_f32_f16 %0, %1, %2, %0"
                   : "+v"(second_pair)
                   : "v"(a1), "v"(b1));
      partial = first_pair + second_pair;
    }
    for (int offset = 4; offset; offset /= 2)
      partial += __shfl_down(partial, offset, 8);
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const float dot = __shfl(partial, item * 8, 32);
      if (lane == 0 && first + item < groups) {
        const int g = first + item;
        total = fmaf(
            dot * scale8(xs[token * groups + g]),
            scale8(ws[std::size_t(Bits == 4 ? row : row / 32) * groups + g]),
            total);
      }
    }
  }
  if (lane == 0) {
    unsigned bits = __float_as_uint(total);
    bits += 0x7fff + ((bits >> 16) & 1);
    y[token * M + row] = std::uint16_t(bits >> 16);
  }
}
} // namespace ds41::gpu

namespace ds41::gpu {
// A derived compute representation, not a new checkpoint quantization. Only
// publish the matrix when every decoded value is exactly finite BF16.
__global__ void expand_fp8_bf16(const std::uint8_t *w,
                                const std::uint8_t *scales, std::uint16_t *out,
                                unsigned *invalid, int outputs, int inputs) {
  const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= std::size_t(outputs) * inputs)
    return;
  const auto row = index / inputs, column = index % inputs;
  const float value =
      fp8(w[index]) * scale8(scales[(row / 32) * (inputs / 32) + column / 32]);
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7f800000u) == 0x7f800000u || (bits & 0xffffu))
    atomicOr(invalid, 1u);
  out[index] = std::uint16_t(bits >> 16);
}
__global__ void expand_fp4_bf16(const std::uint8_t *w,
                                const std::uint8_t *scales, std::uint16_t *out,
                                unsigned *invalid, int outputs, int inputs) {
  const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= std::size_t(outputs) * inputs)
    return;
  const auto row = index / inputs, column = index % inputs;
  constexpr float table[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  const unsigned code =
      (w[row * (inputs / 2) + column / 2] >> (4 * (column & 1))) & 15;
  const float weight = (code & 8) ? -table[code & 7] : table[code & 7];
  const float value =
      weight * scale8(scales[row * (inputs / 32) + column / 32]);
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7f800000u) == 0x7f800000u || (bits & 0xffffu))
    atomicOr(invalid, 1u);
  out[index] = std::uint16_t(bits >> 16);
}
} // namespace ds41::gpu

namespace ds41::gpu {
template <class Input, class Weight, bool Stats = false>
__global__ void row_rms(const Input *x, const Weight *w, void *output,
                        int width, float eps) {
  const auto row = std::size_t(blockIdx.x);
  const int thread = threadIdx.x;
  __shared__ float squares[256];
  float sum = 0;
  for (int k = thread; k < width; k += 256) {
    const float value = as_float(x[row * width + k]);
    sum += value * value;
  }
  squares[thread] = sum;
  __syncthreads();
  for (int offset = 128; offset; offset /= 2) {
    if (thread < offset)
      squares[thread] += squares[thread + offset];
    __syncthreads();
  }
  const float inverse = rsqrtf(squares[0] / float(width) + eps);
  if constexpr (Stats) {
    if (!thread)
      static_cast<float *>(output)[row] = inverse;
  } else {
    for (int k = thread; k < width; k += 256) {
      const float normalized = as_float(x[row * width + k]) * inverse;
      const float value = as_float(w[k]) * normalized;
      if constexpr (std::is_same_v<Input, float>)
        static_cast<float *>(output)[row * width + k] = value;
      else {
        unsigned bits = __float_as_uint(value);
        bits += 0x7fff + ((bits >> 16) & 1);
        static_cast<std::uint16_t *>(output)[row * width + k] =
            std::uint16_t(bits >> 16);
      }
    }
  }
}
} // namespace ds41::gpu

namespace ds41::gpu {
__global__ void ordered_groups(const float *partials, std::uint16_t *out,
                               int groups, int plane) {
  const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= std::size_t(plane))
    return;
  float total = 0;
  for (int group = 0; group < groups; ++group)
    total += partials[std::size_t(group) * plane + index];
  unsigned bits = __float_as_uint(total);
  bits += 0x7fff + ((bits >> 16) & 1);
  out[index] = std::uint16_t(bits >> 16);
}
} // namespace ds41::gpu
