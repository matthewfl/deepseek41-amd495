// Wrapper only. Upstream MIT source remains unmodified and outside this repo.
// Pinned: adelj88/rocm_wmma_gemm ea3aa74fc984b9d1ef7c48b86cdcc45c93b732b2.
#include <rocm_wmma_gemm/kernel/kernel.hpp>
using namespace rocm_wmma_gemm;
using OutputBKernel = kernel_gemm_impl<float, __hip_bfloat16,
    m_layout::col_major, m_layout::row_major, m_layout::col_major,
    8, 2, 2, 6, 4, 1, 4, 128, 0>;
extern "C" void launch_external_output_b(float *out, const __hip_bfloat16 *weights,
                                        const __hip_bfloat16 *input, hipStream_t stream) {
    OutputBKernel::run<<<dim3(220, 1), dim3(512), 0, stream>>>(
        out, weights, input, 5120, 2048, 8192);
}
