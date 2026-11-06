// Private F32 HC factor-after-dot control. One geometry; no serving changes.
#include <cstdint>
#include <hip/hip_runtime.h>
static constexpr int K = 20480, M = 24, N = 2048, T = 8, S = 8, C = 256;
__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    x += __shfl_down(x, d, 32);
  return x;
}
extern "C" __global__ __launch_bounds__(256) void hc_f32_partial(const float *__restrict__ x,
                                                                 const float *__restrict__ w,
                                                                 float *__restrict__ partial) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, token = blockIdx.x * T, split = blockIdx.y;
  __shared__ float xs[T][C];
  float dot[T][3] = {};
  float ss[T] = {};
  // Ascending original K within each of eight contiguous partitions.
  for (int stage = 0; stage < (K / S) / C; ++stage) {
    const int base = split * (K / S) + stage * C;
#pragma unroll
    for (int j = 0; j < T; ++j)
      xs[j][tid] = x[(token + j) * K + base + tid];
    __syncthreads();
#pragma unroll 1
    for (int i = lane; i < C; i += 32) {
      const float a = w[(wave * 3 + 0) * K + base + i], b = w[(wave * 3 + 1) * K + base + i],
                  c = w[(wave * 3 + 2) * K + base + i];
#pragma unroll
      for (int j = 0; j < T; ++j) {
        const float v = xs[j][i];
        dot[j][0] = fmaf(v, a, dot[j][0]);
        dot[j][1] = fmaf(v, b, dot[j][1]);
        dot[j][2] = fmaf(v, c, dot[j][2]);
        if (wave == 0)
          ss[j] = fmaf(v, v, ss[j]);
      }
    }
    __syncthreads(); // All old X readers retire before the next overwrite.
  }
#pragma unroll
  for (int j = 0; j < T; ++j) {
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      float v = wave_sum(dot[j][r]);
      if (lane == 0)
        partial[((token + j) * S + split) * 25 + wave * 3 + r] = v;
    }
    if (wave == 0) {
      float v = wave_sum(ss[j]);
      if (lane == 0)
        partial[((token + j) * S + split) * 25 + 24] = v;
    }
  }
}
extern "C" __global__ __launch_bounds__(256) void hc_f32_finish(const float *__restrict__ partial,
                                                                float *__restrict__ mix, float eps) {
  const int token = blockIdx.x * 8 + (threadIdx.x >> 5), r = threadIdx.x & 31;
  float ss = 0, dot = 0;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    ss += partial[(token * S + s) * 25 + 24];
    if (r < M)
      dot += partial[(token * S + s) * 25 + r];
  }
  if (r < M)
    mix[token * M + r] = dot * rsqrtf(ss / float(K) + eps);
}
extern "C" void hc_f32_rms_dot(const float *x, const float *w, float *partial, float *mix, float eps,
                               hipStream_t stream) {
  hc_f32_partial<<<dim3(N / T, S), 256, 0, stream>>>(x, w, partial);
  hc_f32_finish<<<N / 8, 256, 0, stream>>>(partial, mix, eps);
}
