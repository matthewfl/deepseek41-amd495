#pragma once
#include "ggml.h"
#include "paged_mtp_cohort_journal.h"

static_assert(sizeof(ds41_sample_tail)/8==5150,"cohort C constructor full-tail layout");
namespace luce::deepseek4 {
// Tensor metadata is sufficient to build the same adaptive operator during
// sizing. Payload ownership/materialization belongs to the execution owner.
struct AdaptiveFfnGraphBindings {
    ggml_tensor *pointers = nullptr;
    ggml_tensor *formats = nullptr;
    ggml_tensor *usage = nullptr;
    ggml_tensor *observations = nullptr;

    const common::PagedMtpCohortRows *cohort = nullptr;
    ggml_tensor *cohort_images = nullptr;
    int cohort_first_row = 0;
    int profile_experts = 0;

    bool present() const { return pointers && formats; }

    ggml_tensor *build(ggml_context *ctx, ggml_tensor *input,
                      ggml_tensor *ids, ggml_tensor *routing,
                      ggml_tensor *shared, int intermediate, float clamp) const {
        if (profile_experts) {
            if (!usage || !observations || (cohort && (!cohort_images || !cohort->rows)))
                throw std::logic_error("profiled FFN requires explicit identities and journal ownership");
            return ggml_ds41_profiled_ffn(ctx,input,ids,routing,pointers,formats,
                shared,intermediate,clamp,profile_experts,usage,ggml_cont(ctx,observations),
                cohort?cohort_images:nullptr,cohort?cohort_first_row:0,cohort?int(cohort->rows):0);
        }
        if (cohort) {
            if (!usage || !observations || !cohort_images || !cohort->rows)
                throw std::logic_error("cohort FFN requires admitted identities and all journal images");
            return ggml_ds41_adaptive_ffn_cohort(ctx,input,ids,routing,pointers,formats,
                shared,intermediate,clamp,usage,ggml_cont(ctx,observations),cohort_images,
                cohort_first_row,int(cohort->rows));
        }
        auto *op = ggml_ds41_adaptive_ffn(ctx, input, ids, routing,
                                         pointers, formats, shared, intermediate, clamp);
        if (usage) ggml_ds41_adaptive_ffn_set_journal(op, usage);
        if (observations) op->src[8] = ggml_cont(ctx, observations);
        return op;
    }
};
} // namespace luce::deepseek4
