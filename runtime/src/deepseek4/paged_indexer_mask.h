#pragma once
#include "ggml.h"
namespace luce::common {
// Capacity buckets span multiple causal frontiers. Derive visibility from the
// refreshed position input so a cached graph never reuses a baked frontier.
inline ggml_tensor * deepseek4_paged_indexer_mask(
        ggml_context *ctx, ggml_tensor *position, int rows, int ratio) {
    GGML_ASSERT(position && position->type == GGML_TYPE_I32 &&
                position->ne[0] == 1 && rows > 0 && ratio > 0 &&
                (ratio & (ratio - 1)) == 0);
    auto *visible = ggml_floor(ctx, ggml_scale_bias(ctx,
        ggml_cast(ctx, position, GGML_TYPE_F32), 1.0f / ratio, 1.0f / ratio));
    auto *logical_rows = ggml_arange(ctx, 0.0f, float(rows), 1.0f);
    auto *hidden = ggml_step(ctx, ggml_scale_bias(
        ctx, ggml_sub(ctx, logical_rows, visible), 1.0f, 1.0f));
    auto *mask = ggml_scale(ctx, hidden, -1.0e30f);
    ggml_set_name(mask, "ds41_paged_runtime_causal_mask");
    return mask;
}
}
