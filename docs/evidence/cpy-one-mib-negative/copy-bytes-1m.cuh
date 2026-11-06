#pragma once
#include "common.cuh"
#include <initializer_list>

#if defined(GGML_USE_HIP)
// One owner predicate for both contiguous copies and outer-one concatenations.
// The ordinary CUDA buft includes its admitted locked-host spill allocations;
// foreign, peer-device, standalone host and unknown owners retain old dispatch.
inline bool ggml_cuda_copy_local_owners(ggml_backend_cuda_context & ctx,
                                      std::initializer_list<const ggml_tensor *> tensors) {
    static thread_local int cached_device = -1;
    static thread_local ggml_backend_buffer_type_t cached_type = nullptr;
    if (cached_device != ctx.device) {
        cached_type = ggml_backend_cuda_buffer_type(ctx.device);
        cached_device = ctx.device;
    }
    if (!cached_type) return false;
    for (const ggml_tensor * tensor : tensors) {
        for (unsigned depth = 0; tensor && !tensor->buffer && tensor->view_src && depth < 64; ++depth)
            tensor = tensor->view_src;
        if (!tensor || !tensor->buffer || ggml_backend_buffer_get_type(tensor->buffer) != cached_type)
            return false;
    }
    return true;
}

inline bool ggml_cuda_copy_disjoint(const void * src, size_t source_bytes,
                                    const void * dst, size_t target_bytes) {
    const uintptr_t source = uintptr_t(src), target = uintptr_t(dst);
    return source < target ? source_bytes <= target-source : target_bytes <= source-target;
}

template <bool joined>
static __global__ void ggml_cuda_copy_u128(const uint4 * src0, const uint4 * src1,
                                          uint4 * dst, size_t count0, size_t total) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += size_t(gridDim.x) * blockDim.x) {
        if constexpr (joined) dst[i] = i < count0 ? src0[i] : src1[i-count0];
        else dst[i] = src0[i];
    }
}

// No cast, scratch or pointer-property query. Callers retain their op/shape
// predicates; this helper owns the common physical byte-copy contract.
template <bool joined>
inline bool ggml_cuda_try_copy_bytes(ggml_backend_cuda_context & ctx,
                                     const ggml_tensor * src0, const ggml_tensor * src1,
                                     ggml_tensor * dst) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_OFFSET_AMD + 0x1151 ||
        !src0 || !dst || src0->type != dst->type ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) return false;
    const size_t size0 = ggml_nbytes(src0), total = ggml_nbytes(dst);
    size_t size1 = 0;
    if constexpr (joined) {
        if (!src1 || src1->type != dst->type || !ggml_is_contiguous(src1)) return false;
        size1 = ggml_nbytes(src1);
    }
    if (size0 > SIZE_MAX-size1 || size0+size1 != total || total < (size_t(1) << 20) ||
        !src0->data || !dst->data ||
        ((uintptr_t(src0->data) | uintptr_t(dst->data) | size0 | total) & 15) != 0 ||
        !ggml_cuda_copy_disjoint(src0->data, size0, dst->data, total)) return false;
    if constexpr (joined) {
        if (!src1->data || ((uintptr_t(src1->data) | size1) & 15) != 0 ||
            !ggml_cuda_copy_disjoint(src1->data, size1, dst->data, total) ||
            !ggml_cuda_copy_local_owners(ctx, {src0, src1, dst})) return false;
    } else {
        if (!ggml_cuda_copy_local_owners(ctx, {src0, dst})) return false;
    }
    const size_t count = total / sizeof(uint4);
    const unsigned blocks = (unsigned) std::min<size_t>((count+255)/256, 65535);
    ggml_cuda_copy_u128<joined><<<blocks, 256, 0, ctx.stream()>>>(
        (const uint4 *) src0->data,
        joined ? (const uint4 *) src1->data : nullptr,
        (uint4 *) dst->data, size0/sizeof(uint4), count);
    return true;
}
#endif
