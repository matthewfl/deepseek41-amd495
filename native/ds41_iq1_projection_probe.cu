#include "ds41_iq1_projection.cuh"
extern "C" int ds41_iq1_projection(const uintptr_t * pointers, const uint8_t * formats,
 const int32_t * ids, const float * input, void * scratch, float * output,
 int columns, int rows, int routes, int input_rows, int experts,
 int64_t input_stride, int64_t output_stride, void * stream) {
 return (int) ds41_iq1::launch(pointers, formats, ids, input, scratch, output,
 columns, rows, routes, input_rows, experts, input_stride, output_stride,
 reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int ds41_iq2_projection(const uintptr_t * pointers, const uint8_t * formats,
 const int32_t * ids, const float * input, void * scratch, float * output,
 int columns, int rows, int routes, int input_rows, int experts,
 int64_t input_stride, int64_t output_stride, void * stream) {
 return (int) ds41_iq1::launch_iq2(pointers, formats, ids, input, scratch, output,
 columns, rows, routes, input_rows, experts, input_stride, output_stride,
 reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int ds41_q2_k_projection(const uintptr_t * pointers, const uint8_t * formats,
 const int32_t * ids, const float * input, void * scratch, float * output,
 int columns, int rows, int routes, int input_rows, int experts,
 int64_t input_stride, int64_t output_stride, void * stream) {
 return (int) ds41_iq1::launch_q2_k(pointers, formats, ids, input, scratch, output,
 columns, rows, routes, input_rows, experts, input_stride, output_stride,
 reinterpret_cast<cudaStream_t>(stream));
}