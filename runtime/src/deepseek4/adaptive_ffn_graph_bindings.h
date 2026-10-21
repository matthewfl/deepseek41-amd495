#pragma once
#include "ggml.h"

namespace luce::deepseek4 {
// Tensor metadata is sufficient to build the same adaptive operator during
// sizing. Payload ownership/materialization belongs to the execution owner.
struct AdaptiveFfnGraphBindings {
    ggml_tensor *pointers = nullptr;
    ggml_tensor *formats = nullptr;
    ggml_tensor *usage = nullptr;
    ggml_tensor *observations = nullptr;

    bool present() const { return pointers && formats; }

    ggml_tensor *build(ggml_context *ctx, ggml_tensor *input,
                      ggml_tensor *ids, ggml_tensor *routing,
                      ggml_tensor *shared, int intermediate, float clamp) const {
        auto *op = ggml_ds41_adaptive_ffn(ctx, input, ids, routing,
                                         pointers, formats, shared, intermediate, clamp);
        if (usage) ggml_ds41_adaptive_ffn_set_journal(op, usage);
        if (observations) op->src[8] = ggml_cont(ctx, observations);
        return op;
    }
};
} // namespace luce::deepseek4
