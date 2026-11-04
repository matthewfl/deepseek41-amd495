#pragma once
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include "../ggml-ds41-mxfp8-hilo.h"
namespace {
__global__ void ds41_hilo_split(const float *x, uint16_t *hi, uint16_t *lo, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { hi[i] = q4x_f2bf(x[i]); lo[i] = q4x_f2bf(x[i] - q4x_bf2f(hi[i])); }
}
__global__ __launch_bounds__(MMB_NT, 2) void ds41_hilo_dense(
        const uint8_t *w, const uint16_t *hi, const uint16_t *lo, float *y, int M, int K) {
    constexpr int BM = 64, BN = 32, N = GGML_DS41_MXFP8_HILO_ROWS;
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE], BsLo[BN * MMB_LDS_STRIDE];
    const int m0 = blockIdx.x * BM;
    const size_t stride = size_t(K / QK_MXFP8) * sizeof(block_mxfp8);
    mmb_tile_gemm<BM, BN, 16, 16, 32 + GGML_TYPE_MXFP8, true, false, true>(
        w + size_t(m0) * stride, stride, M - m0, hi, K,
        [&](int row) { return row < N ? row : -1; }, y, nullptr, true, M,
        [&](int row) { return row < N ? row : -1; }, m0, N, As, Bs, nullptr, lo, BsLo);
}
}
bool ggml_cuda_ds41_mxfp8_hilo_supported(const ggml_tensor *dst, int device) {
    if (!dst || dst->op != GGML_OP_MUL_MAT ||
        dst->op_params[GGML_DS41_MXFP8_HILO_PARAM] != GGML_DS41_MXFP8_HILO_TAG ||
        ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_OFFSET_AMD + 0x1151) return false;
    const auto *w = dst->src[0], *x = dst->src[1];
    if (!w || !x || w->type != GGML_TYPE_MXFP8 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        (w->buffer && w->buffer->buft != ggml_backend_cuda_buffer_type(device)) ||
        w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1 || x->ne[0] != w->ne[0] ||
        x->ne[1] != GGML_DS41_MXFP8_HILO_ROWS || dst->ne[0] != w->ne[1] || dst->ne[1] != x->ne[1] ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
        w->view_offs % 8 || x->view_offs % 16 || dst->view_offs % 16) return false;
    return ggml_ds41_mxfp8_hilo_shape(dst->op_params[GGML_DS41_MXFP8_HILO_ROLE_PARAM], w->ne[0], w->ne[1]);
}
void ggml_cuda_ds41_mxfp8_hilo(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    GGML_ASSERT(ggml_cuda_ds41_mxfp8_hilo_supported(dst, ctx.device));
    const auto *w = dst->src[0], *x = dst->src[1];
    GGML_ASSERT(w->data && x->data && dst->data);
    const int K = int(w->ne[0]), M = int(w->ne[1]), count = K * GGML_DS41_MXFP8_HILO_ROWS;
    ggml_cuda_pool_alloc<uint16_t> input(ctx.pool(), size_t(count) * 2);
    auto *hi = input.get(), *lo = hi + count;
    ds41_hilo_split<<<(count + 255) / 256, 256, 0, ctx.stream()>>>((const float *)x->data, hi, lo, count);
    ds41_hilo_dense<<<(M + 63) / 64, MMB_NT, 0, ctx.stream()>>>((const uint8_t *)w->data, hi, lo, (float *)dst->data, M, K);
    CUDA_CHECK(cudaGetLastError());
}
