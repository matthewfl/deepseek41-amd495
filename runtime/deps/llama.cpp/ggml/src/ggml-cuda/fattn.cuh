#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

#include "pool-sizing.h"
// Conservative DS4 D512 eager scratch bound; generic flash paths unsupported.
ggml_cuda_pool_fragment ggml_cuda_size_flash_attn_pool(const ggml_tensor *op, int device);
