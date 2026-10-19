#include "mxfp4_q8.cuh"
#include "native_kernels.cuh"
#include <climits>
#include <cmath>
#include <cstdint>
// Borrowed device buffers and stream supplied by the host engine. No hidden
// allocations, synchronization, or ownership transfer across the ABI.
#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT int ds41_q8_activation(const std::uint16_t *x, std::int8_t *q,
                              float *scales, int groups, void *stream) {
  if (!x || !q || !scales || groups <= 0 || groups > INT_MAX / 32)
    return int(hipErrorInvalidValue);
  hipLaunchKernelGGL(ds41::gpu::q8_activation, dim3((groups + 3) / 4),
                     dim3(128), 0, reinterpret_cast<hipStream_t>(stream), x, q,
                     scales, groups);
  return int(hipGetLastError());
}
EXPORT int ds41_mxfp4_q8_linear(const std::int8_t *x, const float *xs,
                                const std::uint8_t *w, const std::uint8_t *ws,
                                std::uint16_t *y, int rows, int outputs,
                                int inputs, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || outputs > INT_MAX - 3 || inputs <= 0 || inputs % 32)
    return int(hipErrorInvalidValue);
  hipLaunchKernelGGL(ds41::gpu::mxfp4_q8_matvec, dim3((outputs + 3) / 4, rows),
                     dim3(128), 0, reinterpret_cast<hipStream_t>(stream), x, xs,
                     w, ws, y, outputs, inputs);
  return int(hipGetLastError());
}
EXPORT int ds41_activation_quant(const std::uint16_t *x, std::uint8_t *q,
                                 std::uint8_t *scales, int groups,
                                 void *stream) {
  if (!x || !q || !scales || groups <= 0 || groups > INT_MAX / 32)
    return int(hipErrorInvalidValue);
  hipLaunchKernelGGL(ds41::gpu::activation_quant, dim3((groups + 3) / 4),
                     dim3(128), 0, reinterpret_cast<hipStream_t>(stream), x, q,
                     scales, groups);
  return int(hipGetLastError());
}
EXPORT int ds41_linear(const std::uint8_t *x, const std::uint8_t *xs,
                       const std::uint8_t *w, const std::uint8_t *ws,
                       std::uint16_t *y, int rows, int outputs, int inputs,
                       int bits, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || outputs > INT_MAX - 3 || inputs <= 0 || inputs % 32 ||
      (bits != 4 && bits != 8))
    return int(hipErrorInvalidValue);
  if (bits == 4) {
    hipLaunchKernelGGL(ds41::gpu::fp4_matvec, dim3((outputs + 3) / 4, rows),
                       dim3(128), 0, reinterpret_cast<hipStream_t>(stream), x,
                       xs, w, ws, y, outputs, inputs);
  } else {
    hipLaunchKernelGGL(ds41::gpu::fp8_matvec, dim3((outputs + 3) / 4, rows),
                       dim3(128), 0, reinterpret_cast<hipStream_t>(stream), x,
                       xs, w, ws, y, outputs, inputs);
  }
  return int(hipGetLastError());
}
EXPORT int ds41_bf16_linear(const void *x, const std::uint16_t *w, void *y,
                            int rows, int outputs, int inputs, int input_f32,
                            int output_f32, void *stream) {
  if (!x || !w || !y || rows <= 0 || rows > 65535 || outputs <= 0 ||
      outputs > INT_MAX - 3 || inputs <= 0 || inputs > INT_MAX - 32 ||
      (input_f32 != 0 && input_f32 != 1) ||
      (output_f32 != 0 && output_f32 != 1))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid((outputs + 3) / 4, rows), block(128);
  if (input_f32 && output_f32) {
    hipLaunchKernelGGL((ds41::gpu::bf16_linear<float, float>), grid, block, 0,
                       st, static_cast<const float *>(x), w,
                       static_cast<float *>(y), outputs, inputs);
  } else if (input_f32) {
    hipLaunchKernelGGL((ds41::gpu::bf16_linear<float, std::uint16_t>), grid,
                       block, 0, st, static_cast<const float *>(x), w,
                       static_cast<std::uint16_t *>(y), outputs, inputs);
  } else if (output_f32) {
    hipLaunchKernelGGL((ds41::gpu::bf16_linear<std::uint16_t, float>), grid,
                       block, 0, st, static_cast<const std::uint16_t *>(x), w,
                       static_cast<float *>(y), outputs, inputs);
  } else {
    hipLaunchKernelGGL((ds41::gpu::bf16_linear<std::uint16_t, std::uint16_t>),
                       grid, block, 0, st,
                       static_cast<const std::uint16_t *>(x), w,
                       static_cast<std::uint16_t *>(y), outputs, inputs);
  }
  return int(hipGetLastError());
}
EXPORT const char *ds41_hip_error(int status) {
  return hipGetErrorString(hipError_t(status));
}

EXPORT int ds41_linear_grouped(const std::uint8_t *x, const std::uint8_t *xs,
                               const std::uint8_t *w, const std::uint8_t *ws,
                               std::uint16_t *y, int rows, int outputs,
                               int inputs, int bits, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || inputs <= 0 || inputs > 8192 || inputs % 32 ||
      (bits != 4 && bits != 8))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  if (bits == 4) {
    hipLaunchKernelGGL((ds41::gpu::grouped_matvec<4>), dim3(outputs, rows),
                       dim3(128), 0, st, x, xs, w, ws, y, outputs, inputs);
  } else {
    hipLaunchKernelGGL((ds41::gpu::grouped_matvec<8>), dim3(outputs, rows),
                       dim3(128), 0, st, x, xs, w, ws, y, outputs, inputs);
  }
  return int(hipGetLastError());
}

EXPORT int ds41_fp2_linear(const std::uint8_t *x, const std::uint8_t *xs,
                           const std::uint8_t *w, std::uint16_t *y, int rows,
                           int outputs, int inputs, void *stream) {
  if (!x || !xs || !w || !y || rows <= 0 || rows > 65535 || outputs <= 0 ||
      outputs > INT_MAX - 3 || inputs <= 0 || inputs > 8192 || inputs % 32)
    return int(hipErrorInvalidValue);
  hipLaunchKernelGGL(ds41::gpu::fp2_matvec, dim3((outputs + 3) / 4, rows),
                     dim3(128), 0, reinterpret_cast<hipStream_t>(stream), x, xs,
                     w, y, outputs, inputs);
  return int(hipGetLastError());
}

EXPORT int ds41_linear_tiled(const std::uint8_t *x, const std::uint8_t *xs,
                             const std::uint8_t *w, const std::uint8_t *ws,
                             std::uint16_t *y, int rows, int outputs,
                             int inputs, int bits, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || outputs > INT_MAX - 3 || inputs <= 0 || inputs > 8192 ||
      inputs % 32 || (bits != 4 && bits != 8))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid((outputs + 3) / 4, rows), block(128);
  if (bits == 4) {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<4, 4>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  } else {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<8, 4>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  }
  return int(hipGetLastError());
}

EXPORT int ds41_linear_tiled2(const std::uint8_t *x, const std::uint8_t *xs,
                              const std::uint8_t *w, const std::uint8_t *ws,
                              std::uint16_t *y, int rows, int outputs,
                              int inputs, int bits, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || outputs > INT_MAX - 3 || inputs <= 0 || inputs > 8192 ||
      inputs % 32 || (bits != 4 && bits != 8))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid((outputs + 3) / 4, rows), block(128);
  if (bits == 4) {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<4, 2>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  } else {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<8, 2>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  }
  return int(hipGetLastError());
}

EXPORT int ds41_linear_tiled8(const std::uint8_t *x, const std::uint8_t *xs,
                              const std::uint8_t *w, const std::uint8_t *ws,
                              std::uint16_t *y, int rows, int outputs,
                              int inputs, int bits, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || outputs > INT_MAX - 3 || inputs <= 0 || inputs > 8192 ||
      inputs % 32 || (bits != 4 && bits != 8))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid((outputs + 3) / 4, rows), block(128);
  if (bits == 4) {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<4, 8>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  } else {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<8, 8>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  }
  return int(hipGetLastError());
}

EXPORT int ds41_linear_tiled16(const std::uint8_t *x, const std::uint8_t *xs,
                               const std::uint8_t *w, const std::uint8_t *ws,
                               std::uint16_t *y, int rows, int outputs,
                               int inputs, int bits, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || outputs > INT_MAX - 3 || inputs <= 0 || inputs > 8192 ||
      inputs % 32 || (bits != 4 && bits != 8))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid((outputs + 3) / 4, rows), block(128);
  if (bits == 4) {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<4, 16>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  } else {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<8, 16>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  }
  return int(hipGetLastError());
}

EXPORT int ds41_linear_tiled_bits(const std::uint8_t *x, const std::uint8_t *xs,
                                  const std::uint8_t *w, const std::uint8_t *ws,
                                  std::uint16_t *y, int rows, int outputs,
                                  int inputs, int bits, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || outputs > INT_MAX - 3 || inputs <= 0 || inputs > 8192 ||
      inputs % 32 || (bits != 4 && bits != 8))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid((outputs + 3) / 4, rows), block(128);
  if (bits == 4) {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<4, 4, true>), grid, block, 0,
                       st, x, xs, w, ws, y, outputs, inputs);
  } else {
    hipLaunchKernelGGL((ds41::gpu::tiled_matvec<8, 4>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  }
  return int(hipGetLastError());
}

EXPORT int ds41_linear_subgroup(const std::uint8_t *x, const std::uint8_t *xs,
                                const std::uint8_t *w, const std::uint8_t *ws,
                                std::uint16_t *y, int rows, int outputs,
                                int inputs, int bits, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || outputs > INT_MAX - 3 || inputs <= 0 || inputs % 32 ||
      (bits != 4 && bits != 8))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid((outputs + 3) / 4, rows), block(128);
  if (bits == 4) {
    hipLaunchKernelGGL((ds41::gpu::subgroup_matvec<4>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  } else {
    hipLaunchKernelGGL((ds41::gpu::subgroup_matvec<8>), grid, block, 0, st, x,
                       xs, w, ws, y, outputs, inputs);
  }
  return int(hipGetLastError());
}

EXPORT int ds41_linear_dot2(const std::uint8_t *x, const std::uint8_t *xs,
                            const std::uint8_t *w, const std::uint8_t *ws,
                            std::uint16_t *y, int rows, int outputs, int inputs,
                            int bits, void *stream) {
  if (!x || !xs || !w || !ws || !y || rows <= 0 || rows > 65535 ||
      outputs <= 0 || outputs > INT_MAX - 3 || inputs <= 0 || inputs % 32 ||
      (bits != 4 && bits != 8))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  const dim3 grid((outputs + 3) / 4, rows), block(128);
  if (bits == 4) {
    hipLaunchKernelGGL((ds41::gpu::subgroup_matvec<4, true>), grid, block, 0,
                       st, x, xs, w, ws, y, outputs, inputs);
  } else {
    hipLaunchKernelGGL((ds41::gpu::subgroup_matvec<8, true>), grid, block, 0,
                       st, x, xs, w, ws, y, outputs, inputs);
  }
  return int(hipGetLastError());
}

EXPORT int ds41_expand_fp8_bf16(const std::uint8_t *w,
                                const std::uint8_t *scales, std::uint16_t *out,
                                unsigned *invalid, int outputs, int inputs,
                                void *stream) {
  if (!w || !scales || !out || !invalid || outputs <= 0 || inputs <= 0 ||
      inputs % 32 || std::size_t(outputs) * inputs > INT_MAX)
    return int(hipErrorInvalidValue);
  const auto size = std::size_t(outputs) * inputs;
  hipLaunchKernelGGL(ds41::gpu::expand_fp8_bf16, dim3((size + 255) / 256),
                     dim3(256), 0, reinterpret_cast<hipStream_t>(stream), w,
                     scales, out, invalid, outputs, inputs);
  return int(hipGetLastError());
}
EXPORT int ds41_expand_fp4_bf16(const std::uint8_t *w,
                                const std::uint8_t *scales, std::uint16_t *out,
                                unsigned *invalid, int outputs, int inputs,
                                void *stream) {
  if (!w || !scales || !out || !invalid || outputs <= 0 || inputs <= 0 ||
      inputs % 32 || std::size_t(outputs) * inputs > INT_MAX)
    return int(hipErrorInvalidValue);
  const auto size = std::size_t(outputs) * inputs;
  hipLaunchKernelGGL(ds41::gpu::expand_fp4_bf16, dim3((size + 255) / 256),
                     dim3(256), 0, reinterpret_cast<hipStream_t>(stream), w,
                     scales, out, invalid, outputs, inputs);
  return int(hipGetLastError());
}

EXPORT int ds41_f32_linear(const float *x, const float *w, float *y, int rows,
                           int outputs, int inputs, void *stream) {
  if (!x || !w || !y || rows <= 0 || rows > 65535 || outputs <= 0 ||
      outputs > INT_MAX - 3 || inputs <= 0 || inputs > INT_MAX - 32)
    return int(hipErrorInvalidValue);
  hipLaunchKernelGGL((ds41::gpu::bf16_linear<float, float, float>),
                     dim3((outputs + 3) / 4, rows), dim3(128), 0,
                     reinterpret_cast<hipStream_t>(stream), x, w, y, outputs,
                     inputs);
  return int(hipGetLastError());
}

EXPORT int ds41_rms(const void *x, const void *weight, void *out, int rows,
                    int width, int input_f32, int weight_f32, float eps,
                    void *stream) {
  if (!x || !weight || !out || rows <= 0 || rows > 65535 || width <= 0 ||
      width > INT_MAX - 256 || !std::isfinite(eps) || eps <= 0 ||
      (input_f32 != 0 && input_f32 != 1) ||
      (weight_f32 != 0 && weight_f32 != 1))
    return int(hipErrorInvalidValue);
  auto st = reinterpret_cast<hipStream_t>(stream);
  if (input_f32 && weight_f32) {
    hipLaunchKernelGGL((ds41::gpu::row_rms<float, float>), dim3(rows),
                       dim3(256), 0, st, static_cast<const float *>(x),
                       static_cast<const float *>(weight), out, width, eps);
  } else if (input_f32) {
    hipLaunchKernelGGL((ds41::gpu::row_rms<float, std::uint16_t>), dim3(rows),
                       dim3(256), 0, st, static_cast<const float *>(x),
                       static_cast<const std::uint16_t *>(weight), out, width,
                       eps);
  } else if (weight_f32) {
    hipLaunchKernelGGL((ds41::gpu::row_rms<std::uint16_t, float>), dim3(rows),
                       dim3(256), 0, st, static_cast<const std::uint16_t *>(x),
                       static_cast<const float *>(weight), out, width, eps);
  } else {
    hipLaunchKernelGGL(
        (ds41::gpu::row_rms<std::uint16_t, std::uint16_t>), dim3(rows),
        dim3(256), 0, st, static_cast<const std::uint16_t *>(x),
        static_cast<const std::uint16_t *>(weight), out, width, eps);
  }
  return int(hipGetLastError());
}
EXPORT int ds41_row_rsqrt(const float *x, float *out, int rows, int width,
                          float eps, void *stream) {
  if (!x || !out || rows <= 0 || rows > 65535 || width <= 0 ||
      width > INT_MAX - 256 || !std::isfinite(eps) || eps <= 0)
    return int(hipErrorInvalidValue);
  hipLaunchKernelGGL((ds41::gpu::row_rms<float, float, true>), dim3(rows),
                     dim3(256), 0, reinterpret_cast<hipStream_t>(stream), x,
                     static_cast<const float *>(nullptr), out, width, eps);
  return int(hipGetLastError());
}

EXPORT int ds41_ordered_groups(const float *partials, std::uint16_t *out,
                               int groups, int rows, int outputs,
                               void *stream) {
  if (!partials || !out || groups <= 0 || rows <= 0 || outputs <= 0)
    return int(hipErrorInvalidValue);
  const auto wide_plane = std::size_t(rows) * outputs;
  if (wide_plane > INT_MAX || wide_plane * groups > INT_MAX)
    return int(hipErrorInvalidValue);
  const int plane = int(wide_plane);
  hipLaunchKernelGGL(ds41::gpu::ordered_groups,
                     dim3((std::size_t(plane) + 255) / 256), dim3(256), 0,
                     reinterpret_cast<hipStream_t>(stream), partials, out,
                     groups, plane);
  return int(hipGetLastError());
}
