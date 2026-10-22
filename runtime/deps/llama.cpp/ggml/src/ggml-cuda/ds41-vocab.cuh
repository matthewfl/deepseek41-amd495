#pragma once
#include "common.cuh"
void ggml_cuda_op_ds41_vocab_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_ds41_vocab_top1(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
