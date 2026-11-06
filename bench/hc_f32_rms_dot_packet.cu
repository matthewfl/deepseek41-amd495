// Private single readiness discriminator. Qualified baseline included unchanged.
#include "hc_f32_rms_dot.cu"
extern "C" __global__ __launch_bounds__(256) void hc_f32_partial_packet(const float *__restrict__ x,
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
    // Independent coefficient packet; arithmetic below remains ascending K32.
    float coeff[8][3];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int i = lane + q * 32;
#pragma unroll
      for (int r = 0; r < 3; ++r)
        coeff[q][r] = w[(wave * 3 + r) * K + base + i];
    }
#pragma unroll 1
    for (int q = 0; q < 8; ++q) {
      const int i = lane + q * 32;
      const float a = coeff[q][0], b = coeff[q][1], c = coeff[q][2];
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
extern "C" void hc_f32_rms_dot_packet(const float *x, const float *w, float *partial, float *mix, float eps, hipStream_t stream) {
  hc_f32_partial_packet<<<dim3(N / T, S), 256, 0, stream>>>(x, w, partial);
  hc_f32_finish<<<N / 8, 256, 0, stream>>>(partial, mix, eps);
}
