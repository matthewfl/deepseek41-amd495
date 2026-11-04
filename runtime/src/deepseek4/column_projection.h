#pragma once
#include "ggml.h"
#include <algorithm>
namespace luce::common {
inline int projection_part_columns(const ggml_tensor *weights,int columns) {
    if(columns<=0)return 0;
    if(weights->type==GGML_TYPE_Q4_0_ROCMFP4_FAST)return std::max(columns,16);
    // These native kernels reuse each decoded weight across eight columns
    // while preserving the single-column arithmetic order.
    if(weights->type==GGML_TYPE_F16 || weights->type==GGML_TYPE_MXFP8)return std::max(columns,8);
    return columns;
}
// Shared by execution and the allocation proof. Views preserve higher-axis
// strides; every concatenation is an independently owned F32 result.
inline ggml_tensor *build_column_projection(ggml_context *ctx,ggml_tensor *weight,
        ggml_tensor *input,int columns) {
    columns=projection_part_columns(weight,columns);
    if(columns<=0 || input->ne[1]<=columns)return ggml_mul_mat(ctx,weight,input);
    ggml_tensor *result=nullptr;
    for(int64_t first=0;first<input->ne[1];first+=columns) {
        const int64_t count=std::min<int64_t>(columns,input->ne[1]-first);
        auto *part=ggml_view_4d(ctx,input,input->ne[0],count,input->ne[2],input->ne[3],
            input->nb[1],input->nb[2],input->nb[3],size_t(first)*input->nb[1]);
        auto *projected=ggml_mul_mat(ctx,weight,part);
        result=result?ggml_concat(ctx,result,projected,1):projected;
    }
    return result;
}
}
