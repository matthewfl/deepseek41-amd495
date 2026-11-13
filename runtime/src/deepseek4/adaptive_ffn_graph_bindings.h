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

    // Preserve the ordinary full-model operator unless this invocation
    // actually includes fast rows. Policy comes from the authenticated cohort
    // manifest, never from global precision state or GPU readback.
    void select_cohort_profile_banks(ggml_tensor *banks, ggml_tensor *codecs, int experts,
                                     int row_count) {
        if (!cohort || cohort_first_row < 0 || row_count < 1 ||
            size_t(cohort_first_row) > cohort->rows ||
            size_t(row_count) > cohort->rows-size_t(cohort_first_row))
            throw std::invalid_argument("invalid profiled cohort binding range");
        bool fast = false;
        for (int i=0; i<row_count; ++i) {
            const auto profile=cohort->identities[size_t(cohort_first_row+i)].serving_profile;
            if (profile>2) throw std::invalid_argument("invalid cohort serving profile");
            fast |= profile!=0;
        }
        if (!fast) return;
        if (!banks || !codecs || experts<1 || banks->type!=GGML_TYPE_I64 ||
            banks->ne[0]!=3*int64_t(experts) || banks->ne[1]!=6 ||
            ggml_nelements(banks)!=18*int64_t(experts) || !ggml_is_contiguous(banks) ||
            codecs->type!=GGML_TYPE_I8 || ggml_nelements(codecs)!=3*int64_t(experts) ||
            !ggml_is_contiguous(codecs))
            throw std::invalid_argument("missing cohort expert profile banks");
        pointers=banks;formats=codecs;profile_experts=experts;
    }

    // Two bits per row encode the serving profile (not a weight codec).
    // This immutable shape metadata also distinguishes cached gathered graphs.
    void select_row_profile_banks(ggml_tensor *banks,ggml_tensor *codecs,int experts,
                                  uint64_t profiles,int first,int count,int rows) {
        if(rows<1 || rows>16 || first<0 || count<1 || first>rows-count ||
           (profiles>>(2*rows)))
            throw std::invalid_argument("invalid gathered profile range");
        bool fast=false;
        for(int row=0;row<rows;++row) {
            const int profile=int((profiles>>(2*row))&3);
            if(profile==3)throw std::invalid_argument("invalid gathered profile");
            if(row>=first && row<first+count)fast |= profile!=0;
        }
        if(!fast)return;
        if(!banks || !codecs || experts<1 || banks->type!=GGML_TYPE_I64 ||
           banks->ne[0]!=3*int64_t(experts) || banks->ne[1]!=6 ||
           ggml_nelements(banks)!=18*int64_t(experts) || !ggml_is_contiguous(banks) ||
           codecs->type!=GGML_TYPE_I8 || ggml_nelements(codecs)!=3*int64_t(experts) ||
           !ggml_is_contiguous(codecs))
            throw std::invalid_argument("missing gathered expert profile banks");
        pointers=banks;formats=codecs;profile_experts=experts;
    }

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
