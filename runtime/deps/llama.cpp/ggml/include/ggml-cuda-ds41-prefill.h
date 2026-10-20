#pragma once
// Additive private engine seam: existing F32 repeat kernel, no new ggml op.
#include "ggml-cuda.h"
#ifdef __cplusplus
extern "C" {
#endif
// Source [5120,1,rows], destination [5120,4,rows], same native device.
// Caller retains both allocations until its backend stream is fenced.
GGML_BACKEND_API bool ggml_backend_cuda_ds41_init_prefill_hc(
    ggml_backend_t backend,const struct ggml_tensor * embeddings,struct ggml_tensor * residual);
#ifdef __cplusplus
}
#endif
