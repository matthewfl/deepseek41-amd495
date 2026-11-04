#pragma once
#include "column_projection.h"
#include "common/graph_kernel_scratch.h"
#include "ggml-impl.h"
#include "ggml-ds41-mxfp8-hilo.h"
#include "ggml-cuda/pool-sizing.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
namespace luce::deepseek4 {
enum class Mxfp8HiloSizingPolicy { native_only, native_and_hilo_allocation_union };
struct Mxfp8HiloRoleAllocation {
    int role=0;
    size_t native_bytes=0,hilo_bytes=0,native_nodes=0,hilo_nodes=0;
    size_t raw_pool_request=0,pool_charge=0;
};
struct Mxfp8HiloAllocationProfile {
    bool complete=false;
    std::array<Mxfp8HiloRoleAllocation,4> roles{};
    size_t largest_raw_request=0,largest_pool_charge=0;
    std::string reason;
};
Mxfp8HiloAllocationProfile prove_mxfp8_hilo_allocation_profile(
    ggml_backend_buffer_type_t,Mxfp8HiloSizingPolicy);
// Metadata-only alternative, never a payload admission receipt. Refuse real
// buffers/data even in a no_alloc context; execution still uses receipt.matches.
inline ggml_tensor *build_metadata_mxfp8_hilo_projection(ggml_context *ctx,
        ggml_tensor *weight,ggml_tensor *input,int role,Mxfp8HiloSizingPolicy policy) {
    if(policy!=Mxfp8HiloSizingPolicy::native_and_hilo_allocation_union || !ctx ||
        !ggml_get_no_alloc(ctx) || !weight || !input || weight->data || weight->buffer ||
        input->data || input->buffer || weight->type!=GGML_TYPE_MXFP8 ||
        input->type!=GGML_TYPE_F32 || !ggml_is_contiguous(weight) || weight->view_src ||
        !ggml_is_contiguous(input) || input->view_offs%16 || weight->ne[2]!=1 || weight->ne[3]!=1 ||
        input->ne[0]!=weight->ne[0] || !ggml_ds41_mxfp8_hilo_rows(input->ne[1]) || input->ne[2]!=1 || input->ne[3]!=1 ||
        !ggml_ds41_mxfp8_hilo_shape(role,weight->ne[0],weight->ne[1]))return nullptr;
    auto *result=ggml_mul_mat(ctx,weight,input);
    ggml_set_op_params_i32(result,GGML_DS41_MXFP8_HILO_PARAM,GGML_DS41_MXFP8_HILO_TAG);
    ggml_set_op_params_i32(result,GGML_DS41_MXFP8_HILO_ROLE_PARAM,role);
    return result;
}
inline luce::common::GraphKernelScratchEstimate mxfp8_hilo_allocation_union_scratch(
        const luce::common::GraphKernelScratchEstimate &native) {
    if(!native.complete)throw std::invalid_argument("HILO union requires complete native scratch");
    auto result=native;
    size_t largest=0;
    for(const auto shape:{std::array<int64_t,3>{1,1280,32768},{2,8192,5120},{3,2304,5120},{4,6144,25600}})
        largest=std::max(largest,ggml_ds41_mxfp8_hilo_scratch_bytes(shape[0],shape[1],shape[2],12));
    result.transient_charge=std::max(result.transient_charge,ggml_cuda_pool_cold_charge(largest));
    if(result.retained_charge>SIZE_MAX-result.transient_charge)throw std::overflow_error("HILO scratch union");
    result.total_charge=result.transient_charge+result.retained_charge;
    result.largest_request=std::max(result.largest_request,largest);
    return result;
}
}
