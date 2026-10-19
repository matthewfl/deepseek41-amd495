#include "native_kernels.cuh"
#include <climits>
#include <cstdint>
// Borrowed device buffers and stream supplied by the host engine. No hidden
// allocations, synchronization, or ownership transfer across the ABI.
#define EXPORT extern "C" __attribute__((visibility("default")))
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
EXPORT const char *ds41_hip_error(int status) {
  return hipGetErrorString(hipError_t(status));
}
