#pragma once
// IQ1_S expert fallback bridge. Quantization arithmetic adapted from ggml
// quantize.cu (MIT, ggml/llama.cpp contributors); dot product is the original
// vec_dot_iq1_s_q8_1, including its IQ1 grid tables and sum correction.
// This is experimental low-tier execution, not model-quality approval.
#include "ggml-cuda/vecdotq.cuh"
#include <cstdint>

namespace scalar_iq1 {
static __device__ __forceinline__ int wave_row(int row) {
#if defined(__gfx1151__)
    // The builtin is compile-target specific; retain the original row for
    // wave64 overrides, where one hardware wave contains two logical rows.
    if(__builtin_amdgcn_wavefrontsize()==32)return __builtin_amdgcn_readfirstlane(row);
#endif
    return row;
}

static __global__ void quantize_rows(const float * x, block_q8_1 * y,
                                     int columns, int input_rows, int64_t stride) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (column >= columns || row >= input_rows) return;
    float value = x[row * stride + column];
    float amax = warp_reduce_max<32>(fabsf(value));
    float sum = warp_reduce_sum<32>(value);
    float d = amax / 127.f;
    int block = row * (columns / 32) + column / 32;
    y[block].qs[column % 32] = amax == 0.f ? 0 : roundf(value / d);
    if (column % 32 == 0) y[block].ds = make_half2(d, sum);
}

template<int Format, int SelectionFormat = Format>
static __global__ void route_gemv(const uintptr_t * expert_ptrs,
                                  const uint8_t * formats, const int32_t * ids,
                                  const block_q8_1 * x, float * output,
                                  int columns, int rows, int routes, int input_rows,
                                  int experts, int64_t output_stride, const float * final_routing = nullptr) {
    int row = wave_row(blockIdx.x * 4 + threadIdx.x / 32);
    int slot = blockIdx.y;
    int lane = threadIdx.x % 32;
    int expert = ids[slot];
    if (row >= rows || slot >= routes || expert < 0 || expert >= experts) return;
    // All kernels in a mixed launch preserve slots owned by other formats.
    if (formats[expert] != SelectionFormat) return;
    const auto * matrix = reinterpret_cast<const uint8_t *>(expert_ptrs[expert]);
    const auto * vector = x + (slot % input_rows) * (columns / 32);
    const void * weight = matrix + row * (columns / 256) * (Format == 1 ? 50 : Format == 16 ? 66 : 84);
    float value = 0.f;
    for (int segment = lane; segment < columns / (Format == 10 ? 16 : 32); segment += 32) {
        int block = segment / (Format == 10 ? 16 : 8);
        int iqs = segment % (Format == 10 ? 16 : 8);
        if constexpr(Format == 1) value += vec_dot_iq1_s_q8_1(weight, vector + block * 8, block, iqs);
        else if constexpr(Format == 16) value += vec_dot_iq2_xxs_q8_1(weight, vector + block * 8, block, 2 * iqs);
        else value += vec_dot_q2_K_q8_1(weight, vector + block * 8, block, iqs);
    }
    value = warp_reduce_sum<32>(value);
    if (lane == 0) output[slot * output_stride + row] = final_routing ? value * final_routing[slot] : value;
}

// Four output rows share each Q8 input load and the integer sum of its four
// activation bytes. The minimum correction is exactly m * sum(q8), so it need
// not repack m four times and issue a separate dot for every output row.
// Each row retains route_gemv's per-lane float accumulation and reduction order.
template<int SelectionFormat = 16>
static __global__ void route_q2_k_four_rows(const uintptr_t * expert_ptrs,
    const uint8_t * formats, const int32_t * ids, const block_q8_1 * x,
    float * output, int columns, int rows, int routes, int input_rows,
    int experts, int64_t output_stride, const float * final_routing) {
    const int row = wave_row((blockIdx.x * 4 + threadIdx.x / 32) * 4);
    const int slot = blockIdx.y, lane = threadIdx.x % 32;
    if (row >= rows || slot >= routes) return;
    const int expert = ids[slot];
    if (expert < 0 || expert >= experts || formats[expert] != SelectionFormat) return;
    const auto * matrix = reinterpret_cast<const block_q2_K *>(expert_ptrs[expert]);
    const auto * vector = x + (slot % input_rows) * (columns / 32);
    float values[4] = {};
    for (int segment = lane; segment < columns / 16; segment += 32) {
        const int block = segment / 16, iqs = segment % 16;
        int u[4], sums[4];
        float d8[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int offset = 4 * (iqs / 8) + j;
            u[j] = get_int_b4(vector[block * 8 + offset].qs, iqs % 8);
            d8[j] = __low2float(vector[block * 8 + offset].ds);
            sums[j] = ggml_cuda_dp4a(0x01010101, u[j], 0);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (row + r >= rows) continue;
            const auto & weight = matrix[(row + r) * (columns / 256) + block];
            const int v = get_int_b4(weight.qs, iqs);
            const int offset = iqs - iqs % 8 + (iqs % 8) / 4;
            float sum_d = 0.f, sum_m = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int scale = weight.scales[offset + 2 * j];
                const int q = (v >> (2 * j)) & 0x03030303;
                // |dot| <= 4*3*128 and |sum| <= 4*128; both operands
                // fit signed24. Full-rate mul24 is the same integer product.
                sum_d += d8[j] * __mul24(ggml_cuda_dp4a(q, u[j], 0), scale & 15);
                sum_m += d8[j] * __mul24(scale >> 4, sums[j]);
            }
            const float2 dm = __half22float2(weight.dm);
            values[r] += dm.x * sum_d - dm.y * sum_m;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        values[r] = warp_reduce_sum<32>(values[r]);
        if (lane == 0 && row + r < rows)
            output[slot * output_stride + row + r] = final_routing
                ? values[r] * final_routing[slot] : values[r];
    }
}

// One token; input_rows=1 for gate/up, input_rows=routes for down. All strides
// are float elements. q8_scratch holds input_rows*(columns/32)*sizeof(block_q8_1).
// Caller owns descriptor/weight/Q8/output lifetimes until stream completion.
template<int Format>
inline cudaError_t launch_impl(const uintptr_t * expert_ptrs, const uint8_t * formats,
                           const int32_t * ids, const float * input, void * q8_scratch,
                           float * output, int columns, int rows, int routes,
                           int input_rows, int experts, int64_t input_stride,
                           int64_t output_stride, cudaStream_t stream) {
    if (!expert_ptrs || !formats || !ids || !input || !q8_scratch || !output ||
        columns <= 0 || columns % 256 || rows <= 0 || routes <= 0 || experts <= 0 ||
        (input_rows != 1 && input_rows != routes) || input_stride < columns ||
        output_stride < rows) return static_cast<cudaError_t>(1);
    quantize_rows<<<dim3((columns + 127)/128, input_rows), 128, 0, stream>>>(
        input, static_cast<block_q8_1 *>(q8_scratch), columns, input_rows, input_stride);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    route_gemv<Format><<<dim3((rows + 3)/4, routes), 128, 0, stream>>>(
        expert_ptrs, formats, ids, static_cast<const block_q8_1 *>(q8_scratch),
        output, columns, rows, routes, input_rows, experts, output_stride);
    return cudaGetLastError();
}
inline cudaError_t launch(const uintptr_t * pointers,const uint8_t * formats,
 const int32_t *ids,const float *input,void *scratch,float *output,int columns,
 int rows,int routes,int input_rows,int experts,int64_t input_stride,
 int64_t output_stride,cudaStream_t stream) {
 return launch_impl<1>(pointers,formats,ids,input,scratch,output,columns,rows,
 routes,input_rows,experts,input_stride,output_stride,stream);
}
inline cudaError_t launch_iq2(const uintptr_t * pointers,const uint8_t * formats,
 const int32_t *ids,const float *input,void *scratch,float *output,int columns,
 int rows,int routes,int input_rows,int experts,int64_t input_stride,
 int64_t output_stride,cudaStream_t stream) {
 return launch_impl<16>(pointers,formats,ids,input,scratch,output,columns,rows,
 routes,input_rows,experts,input_stride,output_stride,stream);
}

inline cudaError_t launch_q2_k(const uintptr_t * pointers,const uint8_t * formats,
 const int32_t *ids,const float *input,void *scratch,float *output,int columns,
 int rows,int routes,int input_rows,int experts,int64_t input_stride,
 int64_t output_stride,cudaStream_t stream) {
 return launch_impl<10>(pointers,formats,ids,input,scratch,output,columns,rows,
 routes,input_rows,experts,input_stride,output_stride,stream);
}

}
