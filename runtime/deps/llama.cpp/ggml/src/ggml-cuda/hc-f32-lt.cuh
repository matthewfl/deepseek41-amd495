#pragma once
#include "common.cuh"
#include <cstring>
#if defined(GGML_HIP_DS4V_VISION)
#include <hipblaslt/hipblaslt-ext.hpp>
// Private, default-off qualification path. No algorithm sweep or device scratch.
static bool ggml_cuda_hc_f32_lt(ggml_backend_cuda_context &ctx, const ggml_tensor *w,
                                const ggml_tensor *x, ggml_tensor *y) {
    const char *flag = std::getenv("LUCE_DS41_HC_F32_LT_CONTROL");
    if (!flag || std::strcmp(flag, "1") ||
        ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_OFFSET_AMD + 0x1151 ||
        w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        w->ne[0] != 20480 || w->ne[1] != 24 || x->ne[0] != 20480 || x->ne[1] != 2048 ||
        y->ne[0] != 24 || y->ne[1] != 2048 || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 ||
        x->ne[3] != 1 || y->ne[2] != 1 || y->ne[3] != 1 ||
        (!std::strstr(w->name, "hc_attn_fn.weight") && !std::strstr(w->name, "hc_ffn_fn.weight")) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y))
        return false;
    struct choice {
        bool attempted = false, valid = false;
        hipblasLtMatmulAlgo_t algo{};
    };
    static thread_local choice choices[GGML_CUDA_MAX_DEVICES];
    choice &selected = choices[ctx.device];
    hipStreamCaptureStatus capture;
    CUDA_CHECK(hipStreamIsCapturing(ctx.stream(), &capture));
    if ((!selected.attempted || !ctx.f16_lt_handle) && capture != hipStreamCaptureStatusNone)
        return false;
    if (selected.attempted && !selected.valid)
        return false;
    if (!ctx.f16_lt_handle)
        CUBLAS_CHECK(hipblasLtCreate(&ctx.f16_lt_handle));
    struct descriptors {
        hipblasLtMatmulDesc_t op = nullptr;
        hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        ~descriptors() {
            if (pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if (a)
                hipblasLtMatrixLayoutDestroy(a);
            if (b)
                hipblasLtMatrixLayoutDestroy(b);
            if (c)
                hipblasLtMatrixLayoutDestroy(c);
            if (op)
                hipblasLtMatmulDescDestroy(op);
        }
    } d;
    hipblasOperation_t trans = HIPBLAS_OP_T;
    if (hipblasLtMatmulDescCreate(&d.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatmulDescSetAttribute(d.op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans,
                                        sizeof(trans)) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&d.a, HIP_R_32F, 20480, 24, 20480) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&d.b, HIP_R_32F, 20480, 2048, 20480) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&d.c, HIP_R_32F, 24, 2048, 24) != HIPBLAS_STATUS_SUCCESS)
        return false;
    if (!selected.attempted) {
        selected.attempted = true;
        int version = 0;
        if (hipblasLtGetVersion(ctx.f16_lt_handle, &version) != HIPBLAS_STATUS_SUCCESS ||
            version != 100202)
            return false;
        constexpr size_t cap = 256ull << 20;
        hipblasLtMatmulHeuristicResult_t results[16]{};
        int count = 0;
        if (hipblasLtMatmulPreferenceCreate(&d.pref) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulPreferenceSetAttribute(d.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &cap, sizeof(cap)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulAlgoGetHeuristic(ctx.f16_lt_handle, d.op, d.a, d.b, d.c, d.c, d.pref, 16,
                                            results, &count) != HIPBLAS_STATUS_SUCCESS)
            return false;
        int ordinal = -1;
        for (int i = 0; i < count; ++i) {
            if (results[i].state == HIPBLAS_STATUS_SUCCESS && results[i].workspaceSize == 0 &&
                hipblaslt_ext::getIndexFromAlgo(results[i].algo) == 7602) {
                ordinal = i;
                break;
            }
        }
        if (ordinal < 0)
            return false;
        selected.algo = results[ordinal].algo;
        selected.valid = true;
        uint64_t hash = 14695981039346656037ull;
        for (size_t i = 0; i < sizeof(selected.algo); ++i) {
            hash ^= reinterpret_cast<const unsigned char *>(&selected.algo)[i];
            hash *= 1099511628211ull;
        }
        const int solution_index = hipblaslt_ext::getIndexFromAlgo(selected.algo);
        const auto solution =
            hipblaslt_ext::getSolutionNameFromAlgo(ctx.f16_lt_handle, selected.algo);
        const auto kernel = hipblaslt_ext::getKernelNameFromAlgo(ctx.f16_lt_handle, selected.algo);
        std::fprintf(stderr, "[hc-f32-lt-control] solution_index=%d solution=%s kernel=%s\n",
                     solution_index, solution.c_str(), kernel.c_str());
        std::fprintf(stderr,
                     "[hc-f32-lt-control] M24 N2048 K20480 TN compute32F alpha1 beta0 ordinal%d/%d "
                     "algo_fnv=%016llx runtime_version=%d workspace=0\n",
                     ordinal, count, (unsigned long long)hash, version);
    }
    const float alpha = 1, beta = 0;
    // A submission error is fatal, never silently replay over a partially written output.
    CUBLAS_CHECK(hipblasLtMatmul(ctx.f16_lt_handle, d.op, &alpha, w->data, d.a, x->data, d.b, &beta,
                                 y->data, d.c, y->data, d.c, &selected.algo, nullptr, 0,
                                 ctx.stream()));
    return true;
}
#endif
