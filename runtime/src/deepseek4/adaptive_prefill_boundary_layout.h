#pragma once
#include "deepseek4_internal.h"
#include <array>
#include <stdexcept>
namespace luce::common {
// One owner survives serial attention arena reuse. Residuals and CPU carried
// pre coefficients remain in each member's existing chunk transport.
struct AdaptivePrefillCohortBoundaryTensors {
    ggml_tensor *collapsed = nullptr, *split = nullptr;
    std::array<ggml_tensor *,4> member_collapsed{}, member_split{};
    int members = 0, total_rows = 0;
};
inline AdaptivePrefillCohortBoundaryTensors define_adaptive_prefill_cohort_boundary(
        ggml_context *ctx, const DeepSeek4Weights &w,
        const int *rows, int members) {
    if (!ctx || !rows || members < 1 || members > 4 || w.n_embd != 5120 || w.n_hc != 4)
        throw std::invalid_argument("unsupported prefill cohort boundary layout");
    AdaptivePrefillCohortBoundaryTensors out;
    out.members=members;
    for(int i=0;i<members;++i){
        if(rows[i]<1 || rows[i]>2048 || out.total_rows>8192-rows[i])
            throw std::invalid_argument("invalid prefill cohort boundary rows");
        out.total_rows+=rows[i];
    }
    out.collapsed=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,w.n_embd,out.total_rows);
    out.split=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,24,out.total_rows);
    int first=0;
    for(int i=0;i<members;++i){
        out.member_collapsed[size_t(i)]=ggml_view_2d(ctx,out.collapsed,w.n_embd,rows[i],
            out.collapsed->nb[1],size_t(first)*out.collapsed->nb[1]);
        out.member_split[size_t(i)]=ggml_view_2d(ctx,out.split,24,rows[i],
            out.split->nb[1],size_t(first)*out.split->nb[1]);
        first+=rows[i];
    }
    return out;
}
} // namespace luce::common
