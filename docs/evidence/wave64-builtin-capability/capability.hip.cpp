#include <hip/hip_runtime.h>
using v16s = short __attribute__((ext_vector_type(16)));
using v4f = float __attribute__((ext_vector_type(4)));
extern "C" __global__ void wave64_bf16_capability(const short *input, float *output) {
 v16s a,b; v4f c{};
 #pragma unroll
 for(int i=0;i<16;++i){a[i]=input[threadIdx.x*32+i];b[i]=input[threadIdx.x*32+16+i];}
 c=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w64(a,b,c);
 #pragma unroll
 for(int i=0;i<4;++i)output[threadIdx.x*4+i]=c[i];
}
