// Direct scalar port of official inference/kernel.py act_quant(inplace=True):
// BF16 input, groups of32, amax>=1e-4, UE8M0 power-of-two scale, E4M3FN RNE.
// F32 is only the GGML transport; input and dequantized output are BF16-rounded.
#include "ds41-dspark-qat.cuh"
namespace {
static __device__ float bf16_rne(float value) {
    unsigned bits=__float_as_uint(value);
    if((bits&0x7f800000u)!=0x7f800000u)bits+=0x7fffu+((bits>>16)&1u);
    return __uint_as_float(bits&0xffff0000u);
}
static __device__ float e4m3fn_rne(float value) {
    float magnitude=fminf(fabsf(value),448.f);
    // E4M3FN has subnormal spacing 2^-9 and three normal mantissa bits.
    int exponent=int((__float_as_uint(magnitude)>>23)&255u)-127;
    float step=magnitude<0x1p-6f ? 0x1p-9f : __uint_as_float(unsigned(exponent-3+127)<<23);
    float rounded=float(__float2int_rn(magnitude/step))*step;
    return copysignf(fminf(rounded,448.f),value);
}
static __global__ void dspark_fp8_qat(const float *input,float *output,int64_t count) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    float value=i<count?bf16_rne(input[i]):0.f;
    float maximum=fabsf(value);
    for(int offset=16;offset;offset/=2)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffull,maximum,offset,32));
    maximum=fmaxf(maximum,1e-4f);
    // Match reference fast_log2_ceil(amax*(1/448)) bit operations exactly.
    unsigned bits=__float_as_uint(maximum*(1.f/448.f));
    int exponent=int((bits>>23)&255u)-127+int((bits&0x7fffffu)!=0);
    float scale=__uint_as_float(unsigned(exponent+127)<<23);
    float normalized=fminf(fmaxf(value/scale,-448.f),448.f);
    if(i<count)output[i]=bf16_rne(e4m3fn_rne(normalized)*scale);
}
}
void ggml_cuda_op_ds41_dspark_fp8_qat(ggml_backend_cuda_context &ctx,ggml_tensor *dst) {
    const auto *src=dst->src[0];
    GGML_ASSERT(src->type==GGML_TYPE_F32 && dst->type==GGML_TYPE_F32 && ggml_is_contiguous(src));
    GGML_ASSERT(src->ne[0]%32==0 && ggml_are_same_shape(src,dst));
    const int64_t count=ggml_nelements(dst);
    dspark_fp8_qat<<<(count+127)/128,128,0,ctx.stream()>>>((const float*)src->data,(float*)dst->data,count);
    CUDA_CHECK(cudaGetLastError());
}
