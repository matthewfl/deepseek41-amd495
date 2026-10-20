#pragma once
#include "ds41_mixed_ffn.cuh"
// Experimental: input is expanded F32[routes,dim]; each route belongs to one token.
// Caller must enlarge q8_input and native_activation to routes rows.
namespace ds41_mixed {
static __global__ void prepare_native(const uint64_t * pointers,const uint8_t * formats,const int32_t * ids,uint64_t * gathered,const float * input,unsigned short * activation,int dim,int experts,int routes) {
 int i=blockIdx.x*blockDim.x+threadIdx.x,slot=blockIdx.y;
 if(i<6) {int e=ids[slot];gathered[i*routes+slot]=(e>=0&&e<experts&&formats[e]==4)?pointers[i*experts+e]:0;}
 if(i>=dim)return;
 float value=f32(bf16(input[slot*dim+i])),maximum=fabsf(value);
 for(int off=16;off;off/=2)maximum=fmaxf(maximum,__shfl_xor(maximum,off,32));
 maximum=fmaxf(maximum,1e-4f);
 unsigned bits=__float_as_uint(maximum*(1.f/448.f));
 unsigned exponent=((bits>>23)&255)+((bits&0x7fffff)!=0);
 float scale=ds41::gpu::scale8(exponent);
 activation[slot*dim+i]=bf16(ds41::gpu::fp8(ds41::gpu::encode_fp8(value/scale))*scale);
}
inline hipError_t launch_batched(const uint64_t * pointers,const uint8_t * formats,
 const int32_t * ids,const float * input,const float * routing,float * output,
 Workspace w,int dim,int inter,int routes,int experts,int64_t output_stride,
 float limit,hipStream_t stream) {
 if(!pointers||!formats||!ids||!input||!routing||!output||!w.q8_input||!w.q8_hidden||
 !w.gate||!w.up||!w.hidden||!w.routed||!w.native_activation||!w.native_hidden||
 !w.native_quantized||!w.native_output||dim<256||dim>8192||dim%256||inter<256||
 inter>8192||inter%256||routes<1||routes>32||experts<1||output_stride<dim||
 !std::isfinite(limit)||limit<=0)return hipErrorInvalidValue;
 initialize_output<<<(routes*dim+255)/256,256,0,stream>>>(output,formats,ids,dim,routes,experts,output_stride);
 auto error=hipGetLastError();if(error!=hipSuccess)return error;
 // Quantize shared input ONCE, then reuse existing library dot products twice.
 ds41_iq1::quantize_rows<<<dim3((dim+127)/128,routes),128,0,stream>>>(input,static_cast<block_q8_1*>(w.q8_input),dim,routes,dim);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_gemv<16><<<dim3((inter+3)/4,routes),128,0,stream>>>(pointers,formats,ids,
 static_cast<const block_q8_1*>(w.q8_input),w.gate,dim,inter,routes,routes,experts,inter);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_gemv<16><<<dim3((inter+3)/4,routes),128,0,stream>>>(pointers+experts,formats,ids,
 static_cast<const block_q8_1*>(w.q8_input),w.up,dim,inter,routes,routes,experts,inter);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 cold_glu<<<(routes*inter+255)/256,256,0,stream>>>(w.gate,w.up,w.hidden,formats,ids,routing,inter,routes,experts,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128,0,stream>>>(w.hidden,static_cast<block_q8_1*>(w.q8_hidden),inter,routes,inter);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_gemv<10,16><<<dim3((dim+3)/4,routes),128,0,stream>>>(pointers+2*experts,formats,ids,
 static_cast<const block_q8_1*>(w.q8_hidden),output,inter,dim,routes,routes,experts,output_stride,routing);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 prepare_native<<<dim3((dim+127)/128,routes),128,0,stream>>>(pointers,formats,ids,w.routed,input,w.native_activation,dim,experts,routes);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 routed<4,true><<<dim3((inter+7)/8,routes),128,0,stream>>>(w.routed,w.routed+routes,w.routed+3*routes,w.routed+4*routes,w.native_activation,routing,w.native_hidden,inter,dim,dim,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::quantize_hidden<<<(routes*inter+127)/128,128,0,stream>>>(w.native_hidden,w.native_quantized,formats,ids,inter,routes,experts);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 routed<4,false><<<dim3((dim+7)/8,routes),128,0,stream>>>(w.routed+2*routes,nullptr,w.routed+5*routes,nullptr,w.native_quantized,nullptr,w.native_output,dim,inter,inter,0);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_fp4::copy_outputs<<<(routes*dim+127)/128,128,0,stream>>>(w.native_output,output,formats,ids,dim,routes,experts,output_stride);
 return hipGetLastError();
}
}
