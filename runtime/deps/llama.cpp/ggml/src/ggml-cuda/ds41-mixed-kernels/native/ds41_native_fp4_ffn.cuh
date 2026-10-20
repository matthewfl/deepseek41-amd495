#pragma once
// Bridge to the existing routed native FP4 kernel, preserving canonical E2M1
// nibble order, E8M0 scales, BF16 projection/hidden boundaries, FP8 activation
// rounding, clamp, and routing-before-down semantics. No model approximation.
// The flat-fold accumulation differs from reference per-block reduction, as
// already documented by src/hip/routed_gemv.hip. Do not route-weight twice.
#include "../src/hip/routed_gemv.hip"
#include "../src/hip/native_kernels.cuh"

namespace ds41_fp4 {
// source_ptrs[6,experts] = w1,w3,w2,s1,s3,s2. One immutable version/lease owns
// all six addresses. routed_ptrs[6,routes] is GPU-only per-launch scratch.
static __global__ void prepare(const uint64_t * source_ptrs, const uint8_t * formats,
 const int32_t * ids, uint64_t * routed_ptrs, const float * input,
 unsigned short * quantized, int dim, int experts, int routes) {
 int index=blockIdx.x*blockDim.x+threadIdx.x;
 for(int item=index;item<6*routes;item+=gridDim.x*blockDim.x) {
   int projection=item/routes,slot=item%routes,expert=ids[slot];
   routed_ptrs[item]=(expert>=0&&expert<experts&&formats[expert]==4)
      ?source_ptrs[projection*experts+expert]:0;
 }
 if(index>=dim)return;
 float value=f32(bf16(input[index]));
 float maximum=fabsf(value);
 for(int off=16;off;off/=2)maximum=fmaxf(maximum,__shfl_xor(maximum,off,32));
 maximum=fmaxf(maximum,1e-4f);
 unsigned bits=__float_as_uint(maximum*(1.f/448.f));
 unsigned exponent=((bits>>23)&255)+((bits&0x7fffff)!=0);
 float scale=ds41::gpu::scale8(exponent);
 float restored=ds41::gpu::fp8(ds41::gpu::encode_fp8(value/scale))*scale;
 quantized[index]=bf16(restored);
}

static __global__ void quantize_hidden(const unsigned short * input,
 unsigned short * output, const uint8_t * formats,const int32_t * ids,
 int inter,int routes,int experts) {
 int index=blockIdx.x*blockDim.x+threadIdx.x;
 if(index>=inter*routes)return;
 int slot=index/inter,expert=ids[slot];
 if(expert<0||expert>=experts||formats[expert]!=4)return;
 float value=f32(input[index]),maximum=fabsf(value);
 for(int off=16;off;off/=2)maximum=fmaxf(maximum,__shfl_xor(maximum,off,32));
 maximum=fmaxf(maximum,1e-4f);
 unsigned bits=__float_as_uint(maximum*(1.f/448.f));
 unsigned exponent=((bits>>23)&255)+((bits&0x7fffff)!=0);
 float scale=ds41::gpu::scale8(exponent);
 output[index]=bf16(ds41::gpu::fp8(ds41::gpu::encode_fp8(value/scale))*scale);
}

static __global__ void copy_outputs(const unsigned short * input,float * output,
 const uint8_t * formats,const int32_t * ids,int dim,int routes,int experts,
 int64_t output_stride) {
 int index=blockIdx.x*blockDim.x+threadIdx.x;
 if(index>=dim*routes)return;
 int slot=index/dim,expert=ids[slot];
 if(expert>=0&&expert<experts&&formats[expert]==4)
   output[slot*output_stride+index%dim]=f32(input[index]);
}

// Scratch owns6*routesuint64 pointers plusBF16 dim+2*routes*inter+routes*dim
// elements. Caller passes separate aligned allocations/views to avoid hidden
// allocation. routing is F32 GPU route-major weight. Output contributions have
// already been route-weighted before the native down projection.
inline hipError_t launch(const uint64_t * source_ptrs,const uint8_t * formats,
 const int32_t * ids,const float * input,const float * routing,float * output,
 uint64_t * routed_ptrs,unsigned short * activation,unsigned short * hidden,
 unsigned short * quantized_hidden,unsigned short * projected,
 int dim,int inter,int routes,int experts,int64_t output_stride,float limit,
 hipStream_t stream) {
 if(!source_ptrs||!formats||!ids||!input||!routing||!output||!routed_ptrs||
 !activation||!hidden||!quantized_hidden||!projected||dim<128||dim>8192||dim%128||
 inter<128||inter>8192||inter%128||routes<1||routes>32||experts<1||
 output_stride<dim||!std::isfinite(limit)||limit<0)return hipErrorInvalidValue;
 prepare<<<(dim+127)/128,128,0,stream>>>(source_ptrs,formats,ids,routed_ptrs,input,activation,dim,experts,routes);
 auto error=hipGetLastError();if(error!=hipSuccess)return error;
 routed<4,true><<<dim3((inter+7)/8,routes),128,0,stream>>>(routed_ptrs,routed_ptrs+routes,
 routed_ptrs+3*routes,routed_ptrs+4*routes,activation,routing,hidden,inter,dim,0,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 quantize_hidden<<<(routes*inter+127)/128,128,0,stream>>>(hidden,quantized_hidden,formats,ids,inter,routes,experts);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 routed<4,false><<<dim3((dim+7)/8,routes),128,0,stream>>>(routed_ptrs+2*routes,nullptr,
 routed_ptrs+5*routes,nullptr,quantized_hidden,nullptr,projected,dim,inter,inter,0);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 copy_outputs<<<(routes*dim+127)/128,128,0,stream>>>(projected,output,formats,ids,dim,routes,experts,output_stride);
 return hipGetLastError();
}
}
