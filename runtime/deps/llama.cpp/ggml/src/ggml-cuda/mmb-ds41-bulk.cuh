#pragma once
// Included after MMB's tile engines and grouped routing helpers. Compact
// experts reuse those kernels unchanged; native experts use the SAME WMMA
// accumulator with a separate-payload FP4 loader and official BF16/FP8 edges.
#include "../ggml-ds41-bulk.h"
#include "ds41-expert-profile.cuh"

namespace {
__global__ void ds41_bulk_select_profiles(const uint64_t *pointers,const uint8_t *formats,
        const int32_t *ids,int32_t *selected,int rows,int experts,int used,ggml_ds41_bulk_profile_plan plan) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows)return;
    int profile=plan.profile;
    for(int segment=0;segment<plan.count;++segment)
        if(i/used<plan.ends[segment]) {profile=plan.profiles[segment];break;}
    selected[i]=ds41_profile_expert_id(pointers,formats,ids[i],experts,uint64_t(profile));
}
// The legacy scan has one entry per thread and is limited to 1024 experts.
// Banked DS41 uses 1152 IDs. Four entries per thread cover the existing 4096
// descriptor bound without changing the ordinary <=1024-expert launch.
__global__ void ds41_bulk_wide_descriptors(const int32_t *bounds,uint32_t *big,uint32_t *small,
        int experts,int big_max,int small_max,int threshold) {
    __shared__ int sb[4096],ss[4096];
    const int thread=threadIdx.x;
    for(int i=thread;i<big_max;i+=1024)big[i]=UINT32_MAX;
    for(int i=thread;i<small_max;i+=1024)small[i]=UINT32_MAX;
    int big_count[4],small_count[4];
#pragma unroll
    for(int j=0;j<4;++j) {
        const int expert=thread+j*1024;
        const int count=expert<experts?bounds[expert+1]-bounds[expert]:0;
        big_count[j]=count>=threshold?(count+127)/128:0;
        small_count[j]=count>=threshold?0:(count+63)/64;
        sb[expert]=big_count[j];ss[expert]=small_count[j];
    }
    __syncthreads();
    for(int offset=1;offset<4096;offset*=2) {
        int a[4],b[4];
#pragma unroll
        for(int j=0;j<4;++j) {
            const int expert=thread+j*1024;
            a[j]=expert>=offset?sb[expert-offset]:0;
            b[j]=expert>=offset?ss[expert-offset]:0;
        }
        __syncthreads();
#pragma unroll
        for(int j=0;j<4;++j) {sb[thread+j*1024]+=a[j];ss[thread+j*1024]+=b[j];}
        __syncthreads();
    }
#pragma unroll
    for(int j=0;j<4;++j) {
        const int expert=thread+j*1024;
        const int first_big=sb[expert]-big_count[j],first_small=ss[expert]-small_count[j];
        for(int tile=0;tile<big_count[j];++tile)
            if(first_big+tile<big_max)big[first_big+tile]=uint32_t(expert)|(uint32_t(tile)<<16);
        for(int tile=0;tile<small_count[j];++tile)
            if(first_small+tile<small_max)small[first_small+tile]=uint32_t(expert)|(uint32_t(tile)<<16);
    }
}
__device__ __forceinline__ float ds41_bulk_fp8(unsigned code) {
    const unsigned e = (code & 127) >> 3, m = code & 7;
    if ((code & 127) == 127) return __uint_as_float(0x7fc00000u);
    if (!e) return (code & 128) ? -float(m) / 512 : float(m) / 512;
    return __uint_as_float(((code & 128) << 24) | ((e + 120) << 23) | (m << 20));
}
__device__ __forceinline__ unsigned ds41_bulk_encode_fp8(float value) {
    const unsigned sign = __float_as_uint(value) >> 31;
    const float v = fminf(fabsf(value), 448.f);
    unsigned lo = 0, hi = 126;
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (ds41_bulk_fp8(mid) < v) lo = mid + 1; else hi = mid;
    }
    if (lo) {
        const float a = v - ds41_bulk_fp8(lo - 1), b = ds41_bulk_fp8(lo) - v;
        if (a < b || (a == b && !((lo - 1) & 1))) --lo;
    }
    return lo | (sign << 7);
}
__device__ __forceinline__ float ds41_bulk_bf16(uint16_t value) {
    return __uint_as_float(unsigned(value) << 16);
}
__device__ __forceinline__ uint16_t ds41_bulk_quantize(float value) {
    // Caller supplies one warp per contiguous 32-value group.
    float maximum = fabsf(value);
    for (int offset = 16; offset; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
    maximum = fmaxf(maximum, 1e-4f);
    const unsigned bits = __float_as_uint(maximum * (1.f / 448.f));
    const unsigned exponent = ((bits >> 23) & 255) + ((bits & 0x7fffff) != 0);
    const float scale = __uint_as_float(exponent == 255 ? 0x7fc00000u : exponent ? exponent << 23 : 0x00400000u);
    return q4x_f2bf(ds41_bulk_fp8(ds41_bulk_encode_fp8(value / scale)) * scale);
}
__global__ void ds41_bulk_input(const float *input, uint16_t *compact, uint16_t *native, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    compact[i] = q4x_f2bf(input[i]);
    if(native)native[i] = ds41_bulk_quantize(ds41_bulk_bf16(compact[i]));
}

// Native projection tiles stream the exact six-address resident expert
// version. There is no persistent packed shadow and no token-wise GEMV loop.
template <int Projection, int BN, int WTM, int WTN>
__global__ void __launch_bounds__(MMB_NT, 2) ds41_bulk_native_project(
        const uint64_t *pointers, const uint8_t *formats, const uint16_t *input,
        float *output, const int32_t *ids_src, const int32_t *ids_dst,
        const int32_t *bounds, const uint32_t *desc, int M, int K, int experts) {
    constexpr int BM = 64;
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const uint32_t descriptor = desc[blockIdx.y];
    if (descriptor == UINT32_MAX) return;
    const int expert = descriptor & 0xffff, tile = descriptor >> 16;
    if (formats[expert] != 4) return;
    const int row0 = bounds[expert] + tile * BN;
    const int count = bounds[expert + 1] - row0;
    const int m0 = blockIdx.x * BM;
    const auto *weight = reinterpret_cast<const uint8_t *>(pointers[Projection * experts + expert]);
    const auto *scale = reinterpret_cast<const uint8_t *>(pointers[(Projection + 3) * experts + expert]);
    if (!weight || !scale) {
        mmb_invalid_expert_tile<BM, BN, false>(output, nullptr, true, ids_dst, row0, count, M, m0);
        return;
    }
    mmb_tile_gemm<BM, BN, WTM, WTN, -4, true>(
        weight + size_t(m0) * (K / 2), K / 2, M - m0, input, K,
        [&](int row) { return row < count ? ids_src[row0 + row] : -1; },
        output, nullptr, true, M,
        [&](int row) { return row < count ? ids_dst[row0 + row] : -1; },
        m0, count, As, Bs, scale + size_t(m0) * (K / 32));
}

template <int BN, int WTM, int WTN>
__global__ void __launch_bounds__(MMB_NT, 2) ds41_bulk_native_gate_up(
        const uint64_t *pointers, const uint8_t *formats, const uint16_t *input,
        uint16_t *hidden, const float *routing, const int32_t *ids_src,
        const int32_t *ids_dst, const int32_t *bounds, const uint32_t *desc,
        int M, int K, int experts, float limit) {
    constexpr int BM = 64;
    __shared__ __align__(16) uint16_t Ag[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Au[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const uint32_t descriptor = desc[blockIdx.y];
    if (descriptor == UINT32_MAX) return;
    const int expert = descriptor & 0xffff, tile = descriptor >> 16;
    if (formats[expert] != 4) return;
    const int row0 = bounds[expert] + tile * BN;
    const int count = bounds[expert + 1] - row0;
    const int m0 = blockIdx.x * BM;
    const auto *gate = reinterpret_cast<const uint8_t *>(pointers[expert]);
    const auto *up = reinterpret_cast<const uint8_t *>(pointers[experts + expert]);
    const auto *gs = reinterpret_cast<const uint8_t *>(pointers[3 * experts + expert]);
    const auto *us = reinterpret_cast<const uint8_t *>(pointers[4 * experts + expert]);
    if (!gate || !up || !gs || !us) {
        mmb_invalid_expert_tile<BM, BN, false>(nullptr, hidden, false, ids_dst, row0, count, M, m0);
        return;
    }
    mmb_tile_gemm_glu<BM, BN, WTM, WTN, -4, true, true>(
        gate + size_t(m0) * (K / 2), up + size_t(m0) * (K / 2), K / 2,
        M - m0, input, K,
        [&](int row) { return row < count ? ids_src[row0 + row] : -1; },
        nullptr, hidden, false, M,
        [&](int row) { return row < count ? ids_dst[row0 + row] : -1; },
        m0, count, Ag, Au, Bs, limit,
        gs + size_t(m0) * (K / 32), us + size_t(m0) * (K / 32), routing);
}

__global__ void ds41_bulk_native_hidden(const uint16_t *input, uint16_t *output,
        const int32_t *ids, const uint8_t *formats, int inter, int rows, int experts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * inter) return;
    const int expert = ids[i / inter];
    if (expert < 0 || expert >= experts || formats[expert] != 4) return;
    output[i] = ds41_bulk_quantize(ds41_bulk_bf16(input[i]));
}
__global__ void ds41_bulk_combine(const float *routed, const float *shared,
        const float *routing, const int32_t *ids, const uint8_t *formats,
        float *output, int dim, int routes, int tokens, int experts, int policy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim * tokens) return;
    const int token = i / dim, column = i % dim;
    float sum = 0;
    for (int route = 0; route < routes; ++route) {
        const int row = token * routes + route;
        const int expert = ids[row];
        if (expert < 0 || expert >= experts || routing[row] == 0) continue;
        const int format=formats[expert];
        const bool covered=format==16 || (format==1 && (policy&GGML_DS41_BULK_ALLOW_IQ1)) ||
            (format==4 && !(policy&GGML_DS41_BULK_COMPACT_ONLY));
        if(!covered) {sum=__uint_as_float(0x7fc00000u);continue;}
        const float value = routed[size_t(row) * dim + column];
        // Native hidden was route weighted before FP8/down. Compact MMB
        // retains its established route-weight-after-down arithmetic.
        const float contribution = formats[expert] == 4
            ? ds41_bulk_bf16(q4x_f2bf(value)) : __fmul_rn(value, routing[row]);
        sum = __fadd_rn(sum, contribution);
    }
    output[i] = __fadd_rn(sum, shared[i]);
}
} // namespace

bool ggml_cuda_ds41_bulk_ffn_supported(const ggml_tensor *op) {
    if (!op || op->type != GGML_TYPE_F32) return false;
    for (int i = 0; i <= 6; ++i) if (!op->src[i] || !ggml_is_contiguous(op->src[i])) return false;
    int inter; float limit;
    memcpy(&inter, op->op_params, sizeof(inter));
    memcpy(&limit, reinterpret_cast<const char *>(op->op_params) + sizeof(inter), sizeof(limit));
    const int logical=op->op_params[GGML_DS41_BULK_PROFILE_EXPERTS_PARAM];
    const auto plan=ggml_ds41_bulk_read_plan(op->op_params);
    const int expected_policy=ggml_ds41_bulk_plan_policy(plan,op->ne[1]);
    if(logical<0 || logical>4096/3 || expected_policy<0 ||
       (logical ? op->src[3]->ne[0]!=3*logical : (plan.profile!=0 || plan.count!=0)))return false;
    const auto w = logical
        ? ggml_ds41_bulk_profile_layout(op->ne[0],inter,op->src[1]->ne[0],op->ne[1],logical)
        : ggml_ds41_bulk_layout(op->ne[0],inter,op->src[1]->ne[0],op->ne[1],op->src[3]->ne[0]);
    const int compact_tiers=op->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM];
    if(logical && compact_tiers!=expected_policy)return false;
    return (compact_tiers>=0 && compact_tiers<=3) && w.bytes && std::isfinite(limit) && limit > 0 &&
        op->src[0]->type == GGML_TYPE_F32 && ggml_are_same_shape(op, op->src[0]) &&
        op->src[1]->type == GGML_TYPE_I32 && op->src[1]->ne[1] == op->ne[1] &&
        op->src[2]->type == GGML_TYPE_F32 && ggml_are_same_shape(op->src[1], op->src[2]) &&
        op->src[3]->type == GGML_TYPE_I64 && ggml_nelements(op->src[3]) == 6 * op->src[3]->ne[0] &&
        op->src[4]->type == GGML_TYPE_I8 && ggml_nelements(op->src[4]) == op->src[3]->ne[0] &&
        op->src[5]->type == GGML_TYPE_I8 && ggml_nbytes(op->src[5]) >= w.bytes &&
        op->src[6]->type == GGML_TYPE_F32 && ggml_are_same_shape(op, op->src[6]);
}

void ggml_cuda_op_ds41_bulk_ffn(ggml_backend_cuda_context &ctx, ggml_tensor *op) {
    GGML_ASSERT(ggml_cuda_ds41_bulk_ffn_supported(op));
    int inter; float limit;
    memcpy(&inter, op->op_params, sizeof(inter));
    memcpy(&limit, reinterpret_cast<const char *>(op->op_params) + sizeof(inter), sizeof(limit));
    const int dim = op->ne[0], tokens = op->ne[1], routes = op->src[1]->ne[0];
    const int experts = op->src[3]->ne[0], rows = routes * tokens;
    const int logical=op->op_params[GGML_DS41_BULK_PROFILE_EXPERTS_PARAM];
    const auto plan=ggml_ds41_bulk_read_plan(op->op_params);
    const auto w = logical?ggml_ds41_bulk_profile_layout(dim,inter,routes,tokens,logical)
                         :ggml_ds41_bulk_layout(dim,inter,routes,tokens,experts);
    auto *scratch = static_cast<uint8_t *>(op->src[5]->data);
    auto *compact = reinterpret_cast<uint16_t *>(scratch + w.compact_input);
    auto *native = reinterpret_cast<uint16_t *>(scratch + w.native_input);
    auto *hidden = reinterpret_cast<uint16_t *>(scratch + w.hidden);
    auto *native_hidden = reinterpret_cast<uint16_t *>(scratch + w.native_hidden);
    auto *routed = reinterpret_cast<float *>(scratch + w.routed);
    auto *ids_src = reinterpret_cast<int32_t *>(scratch + w.ids_src);
    auto *ids_dst = reinterpret_cast<int32_t *>(scratch + w.ids_dst);
    auto *bounds = reinterpret_cast<int32_t *>(scratch + w.bounds);
    auto *big = reinterpret_cast<uint32_t *>(scratch + w.desc_big);
    auto *small = reinterpret_cast<uint32_t *>(scratch + w.desc_small);
    const auto *ids = static_cast<const int32_t *>(op->src[1]->data);
    const auto *routing = static_cast<const float *>(op->src[2]->data);
    const auto *pointers = static_cast<const uint64_t *>(op->src[3]->data);
    const auto *formats = static_cast<const uint8_t *>(op->src[4]->data);
    const auto table = reinterpret_cast<const void *const *>(pointers);
    const int policy=op->op_params[GGML_DS41_BULK_EXPERT_POLICY_PARAM];
    const bool compact_only=(policy & GGML_DS41_BULK_COMPACT_ONLY)!=0;
    auto stream = ctx.stream();
    if(logical) {
        auto *selected=reinterpret_cast<int32_t*>(scratch+w.selected_ids);
        ds41_bulk_select_profiles<<<(rows+255)/256,256,0,stream>>>(pointers,formats,ids,selected,rows,logical,routes,plan);
        CUDA_CHECK(cudaGetLastError());
        ids=selected;
    }
    ds41_bulk_input<<<(dim * tokens + 255) / 256, 256, 0, stream>>>(
        static_cast<const float *>(op->src[0]->data), compact, compact_only?nullptr:native, dim * tokens);
    if (!ggml_cuda_launch_mm_ids_bounded(ctx, ids, ids_src, ids_dst, bounds,
            experts, tokens, routes, 1, routes, 1, stream))
        ggml_cuda_launch_mm_ids_helper(ids, ids_src, ids_dst, bounds,
            experts, tokens, routes, 1, routes, 1, stream);
    // Reserved operator parameter is used only by the synthetic tile-policy probe.
    // Zero keeps the production policy. All policies fit the existing workspace:
    // big_tiles bounds ceil(rows/128) plus one tail per expert.
    const int threshold = ggml_ds41_bulk_big_threshold(op->op_params[GGML_DS41_BULK_TILE_POLICY_PARAM]);
    GGML_ASSERT(threshold == 64 || threshold == 65 || threshold == 96 || threshold == 128);
    if(experts<=1024)
        mmb_build_desc2<<<1,1024,0,stream>>>(bounds,big,small,experts,w.big_tiles,w.small_tiles,128,64,threshold);
    else
        ds41_bulk_wide_descriptors<<<1,1024,0,stream>>>(bounds,big,small,experts,w.big_tiles,w.small_tiles,threshold);
    const dim3 big_inter((inter + 63) / 64, w.big_tiles), small_inter((inter + 63) / 64, w.small_tiles);
    const dim3 big_dim((dim + 63) / 64, w.big_tiles), small_dim((dim + 63) / 64, w.small_tiles);
    constexpr int IQ2 = 32 + GGML_TYPE_IQ2_XXS, Q2 = 32 + GGML_TYPE_Q2_K;
#if defined(DS41_MMB_PAIRED_BM128)
    const dim3 paired_big((inter + 127) / 128, w.big_tiles);
#if defined(DS41_MMB_IQ2_PREFETCH)
    // Only the qualified complete-weight-row shape uses the cached selector decoder.
    // The original kernel handles other shapes without changing its guards or owners.
    if (inter == 2304 && dim == 5120) {
    mmb_iq2_selector_routed_glu_kernel<128,128,32,64,IQ2,true><<<paired_big,MMB_NT,0,stream>>>(
        nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,
        ids_src,ids_dst,bounds,big,inter,dim,limit,formats);
    } else
#endif
    {
    mmb_routed_glu_kernel<128,128,32,64,IQ2,true><<<paired_big,MMB_NT,0,stream>>>(
        nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,
        ids_src,ids_dst,bounds,big,inter,dim,limit,formats);
    }
#else
    mmb_routed_glu_kernel<64,128,32,32,IQ2,true><<<big_inter,MMB_NT,0,stream>>>(
        nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,
        ids_src,ids_dst,bounds,big,inter,dim,limit,formats);
#endif
    mmb_routed_glu_kernel<64,64,16,32,IQ2,true><<<small_inter,MMB_NT,0,stream>>>(
        nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,
        ids_src,ids_dst,bounds,small,inter,dim,limit,formats);
    // Reuse the existing generic IQ1_S decoder and WMMA tiles. This is a
    // profile-owned opt-in; ordinary full serving keeps its existing launches.
    if(policy & GGML_DS41_BULK_ALLOW_IQ1) {
        constexpr int IQ1=32+GGML_TYPE_IQ1_S;
        mmb_routed_glu_kernel<64,128,32,32,IQ1,true><<<big_inter,MMB_NT,0,stream>>>(
            nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,
            ids_src,ids_dst,bounds,big,inter,dim,limit,formats);
        mmb_routed_glu_kernel<64,64,16,32,IQ1,true><<<small_inter,MMB_NT,0,stream>>>(
            nullptr,nullptr,table,table+experts,0,compact,nullptr,hidden,false,
            ids_src,ids_dst,bounds,small,inter,dim,limit,formats);
    }
#define DS41_NATIVE_PROJECT(P, INPUT, OUTPUT, M, K, BIG, SMALL, SOURCE) \
    ds41_bulk_native_project<P,128,32,32><<<BIG,MMB_NT,0,stream>>>(pointers,formats,INPUT,OUTPUT,SOURCE,ids_dst,bounds,big,M,K,experts); \
    ds41_bulk_native_project<P,64,16,32><<<SMALL,MMB_NT,0,stream>>>(pointers,formats,INPUT,OUTPUT,SOURCE,ids_dst,bounds,small,M,K,experts)
    if(!compact_only) {
    ds41_bulk_native_gate_up<128,32,32><<<big_inter,MMB_NT,0,stream>>>(
        pointers,formats,native,hidden,routing,ids_src,ids_dst,bounds,big,inter,dim,experts,limit);
    ds41_bulk_native_gate_up<64,16,32><<<small_inter,MMB_NT,0,stream>>>(
        pointers,formats,native,hidden,routing,ids_src,ids_dst,bounds,small,inter,dim,experts,limit);
    ds41_bulk_native_hidden<<<(rows*inter+255)/256,256,0,stream>>>(hidden,native_hidden,ids,formats,inter,rows,experts);
    }
    const dim3 compact_big_dim((dim + 127) / 128, w.big_tiles);
    const dim3 compact_small_dim((dim + 127) / 128, w.small_tiles);
    mmb_routed_kernel<128,128,32,64,Q2><<<compact_big_dim,MMB_NT,0,stream>>>(
        nullptr,table+2*experts,0,hidden,routed,nullptr,true,ids_dst,ids_dst,bounds,big,dim,inter,formats);
    mmb_routed_kernel<128,64,32,32,Q2><<<compact_small_dim,MMB_NT,0,stream>>>(
        nullptr,table+2*experts,0,hidden,routed,nullptr,true,ids_dst,ids_dst,bounds,small,dim,inter,formats);
    if(policy & GGML_DS41_BULK_ALLOW_IQ1) {
        constexpr int IQ1=32+GGML_TYPE_IQ1_S;
        mmb_routed_kernel<128,128,32,64,IQ1><<<compact_big_dim,MMB_NT,0,stream>>>(
            nullptr,table+2*experts,0,hidden,routed,nullptr,true,ids_dst,ids_dst,bounds,big,dim,inter,formats);
        mmb_routed_kernel<128,64,32,32,IQ1><<<compact_small_dim,MMB_NT,0,stream>>>(
            nullptr,table+2*experts,0,hidden,routed,nullptr,true,ids_dst,ids_dst,bounds,small,dim,inter,formats);
    }
    if(!compact_only) {
        DS41_NATIVE_PROJECT(2,native_hidden,routed,dim,inter,big_dim,small_dim,ids_dst);
    }
#undef DS41_NATIVE_PROJECT
    ds41_bulk_combine<<<(dim*tokens+255)/256,256,0,stream>>>(routed,
        static_cast<const float *>(op->src[6]->data),routing,ids,formats,
        static_cast<float *>(op->data),dim,routes,tokens,experts,policy);
    CUDA_CHECK(cudaGetLastError());
}
