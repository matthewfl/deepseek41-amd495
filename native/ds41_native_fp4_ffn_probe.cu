#include "ds41_native_fp4_ffn.cuh"
extern "C" int ds41_native_fp4_ffn(const uint64_t *source_ptrs,const uint8_t *formats,
 const int32_t *ids,const float *input,const float *routing,float *output,
 uint64_t *routed_ptrs,unsigned short *activation,unsigned short *hidden,
 unsigned short *quantized_hidden,unsigned short *projected,
 int dim,int inter,int routes,int experts,int64_t output_stride,float limit,void *stream) {
 return (int)ds41_fp4::launch(source_ptrs,formats,ids,input,routing,output,routed_ptrs,
 activation,hidden,quantized_hidden,projected,dim,inter,routes,experts,output_stride,
 limit,reinterpret_cast<hipStream_t>(stream));
}
