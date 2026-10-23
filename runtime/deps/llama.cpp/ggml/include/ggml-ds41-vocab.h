#pragma once
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
// Proposal-only biased shortlist. Bias participates in selection and original
// BF16 reranking. The result contains IDs, never a probability distribution.
GGML_API struct ggml_tensor * ggml_ds41_vocab_top1_bias(struct ggml_context *ctx,
    struct ggml_tensor *weights, struct ggml_tensor *packed,
    struct ggml_tensor *queries, struct ggml_tensor *bias, int candidates);
#ifdef __cplusplus
}
#endif
