#pragma once
#include "common.cuh"
#if defined(GGML_USE_HIP)
void ggml_cuda_op_ds41_adaptive_ffn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_ds41_adaptive_ffn_supported(const ggml_tensor * dst);
#endif

void ggml_cuda_op_ds41_prefill_capture(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_ds41_prefill_capture_supported(const ggml_tensor * dst);

#if defined(GGML_USE_HIP)
bool ggml_cuda_ds41_commit_prefill(ggml_backend_cuda_context&ctx,void*committed,
    const void*tentative,size_t stride,int experts,int layers,uint64_t rows,
    const void*epochs,void*device_status,int*host_status);
#endif
