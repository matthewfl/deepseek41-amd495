#include "common.cuh"

bool ggml_cuda_top_k_qsa_supported(const ggml_tensor * op);

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#include "pool-sizing.h"
// Non-executing scratch query; generic device-wide/CUB routes are unsupported.
ggml_cuda_pool_fragment ggml_cuda_size_top_k_pool(const ggml_tensor *op, int device);
