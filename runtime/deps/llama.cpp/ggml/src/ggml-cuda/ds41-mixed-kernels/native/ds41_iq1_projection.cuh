#pragma once
// IQ1_S expert fallback bridge. Quantization arithmetic adapted from ggml
// quantize.cu (MIT, ggml/llama.cpp contributors); dot product is the original
// vec_dot_iq1_s_q8_1, including its IQ1 grid tables and sum correction.
// This is experimental low-tier execution, not model-quality approval.
#include "../../vecdotq.cuh"
#include <cstdint>

namespace ds41_iq1 {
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
    int row = blockIdx.x * 4 + threadIdx.x / 32;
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
