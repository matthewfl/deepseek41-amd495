#include "common.cuh"

void argsort_qsa_bitonic_cuda(const float * x, int * dst, const int * valid, cudaStream_t stream);

void ggml_cuda_op_argsort(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#if defined(GGML_CUDA_USE_CUB) || defined(GGML_CUDA_USE_HIPCUB)
void argsort_f32_i32_cuda_cub(ggml_cuda_pool & pool,
                              const float *    x,
                              int *            dst,
                              const int        ncols,
                              const int        nrows,
                              ggml_sort_order  order,
                              cudaStream_t     stream);
#endif  // GGML_CUDA_USE_CUB || GGML_CUDA_USE_HIPCUB
void argsort_f32_i32_cuda_bitonic(const float *   x,
                                  int *           dst,
                                  const int       ncols,
                                  const int       nrows,
                                  ggml_sort_order order,
                                  cudaStream_t    stream);

#include "pool-sizing.h"
// Eager HIP null-temporary query, mirroring production sort dispatch.
ggml_cuda_pool_fragment ggml_cuda_size_argsort_cub_pool(
    int columns, int rows, ggml_sort_order order, int device);
