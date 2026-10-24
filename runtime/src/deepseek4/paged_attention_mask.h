#pragma once
#include "ggml.h"
#include <vector>
namespace luce::common {
// Preserve already-rounded lane masks; only add exact negative-infinity padding.
inline ggml_tensor *paged_attention_consecutive_mask(ggml_context *ctx,
                                                     const std::vector<ggml_tensor *> &lanes,
                                                     int window, int64_t compressed_rows,
                                                     ggml_tensor *negative_infinity_f32) {
    auto *scalar = ggml_cast(ctx, negative_infinity_f32, GGML_TYPE_F16);
    const auto hidden = [&](int64_t rows) {
        return ggml_repeat(ctx, scalar, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rows, 1));
    };
    ggml_tensor *masks = nullptr;
    for (int t = 0; t < int(lanes.size()); ++t) {
        auto *mask = lanes[size_t(t)];
        GGML_ASSERT(mask && mask->type == GGML_TYPE_F16 && mask->ne[1] == 1);
        const int64_t present = mask->ne[0] - window;
        GGML_ASSERT(present >= 0 && present <= compressed_rows);
        auto *raw = ggml_view_2d(ctx, mask, window, 1, mask->nb[1], 0);
        if (t)
            raw = ggml_concat(ctx, hidden(t), raw, 0);
        if (t + 1 < int(lanes.size()))
            raw = ggml_concat(ctx, raw, hidden(lanes.size() - t - 1), 0);
        auto *comp = ggml_view_2d(ctx, mask, present, 1, mask->nb[1], window * sizeof(ggml_fp16_t));
        if (present < compressed_rows)
            comp = ggml_concat(ctx, comp, hidden(compressed_rows - present), 0);
        mask = ggml_concat(ctx, raw, comp, 0);
        masks = masks ? ggml_concat(ctx, masks, mask, 1) : mask;
    }
    return masks;
}
} // namespace luce::common
