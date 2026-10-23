// Adapted scheduling/shared lookup from Gufo 5c8bb390 (identical89d6185)
// ds4_rocm_iq2_gate.hip.hpp::moe_gate_up_mid_decode_lut_qwarp32_kernel.
// Retains our Q8_1 per32 scales, packed IQ2 codec, and SwiGLU boundary.
/*
MIT License

Copyright (c) 2026 gufo contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
namespace ds41_mixed {
static __global__ void __launch_bounds__(256) compact_gate_up_gufo(const uint64_t * pointers,
 const uint8_t * formats,const int32_t * ids,const block_q8_1 * input,
 float * hidden,int dim,int inter,int routes,int input_rows,int experts,float limit) {
 const int lane=threadIdx.x%8,row_lane=threadIdx.x/8,slot=blockIdx.y;
 const int expert=ids[slot];
 if(expert<0||expert>=experts||formats[expert]!=16){
  if(lane==0)for(int rr=0;rr<4;++rr){int row=blockIdx.x*128+row_lane+rr*32;if(row<inter)hidden[slot*inter+row]=0.f;}
  return;
 }
 __shared__ uint2 grid[256];grid[threadIdx.x]=reinterpret_cast<const uint2*>(iq2xxs_grid)[threadIdx.x];
 __syncthreads();
 const auto *vector=input+(slot%input_rows)*(dim/32);
 for(int rr=0;rr<4;++rr){
  const int row=blockIdx.x*128+row_lane+rr*32;if(row>=inter)continue;
  const size_t offset=size_t(row)*(dim/256)*sizeof(block_iq2_xxs);
  const auto *gate=reinterpret_cast<const uint8_t*>(pointers[expert])+offset;
  const auto *up=reinterpret_cast<const uint8_t*>(pointers[experts+expert])+offset;
  float a=0.f,b=0.f;
  for(int segment=lane;segment<dim/32;segment+=8){int block=segment/8,iqs=2*(segment%8);
   a+=vec_dot_iq2_xxs_q8_1_grid(gate,vector+block*8,block,iqs,grid);
   b+=vec_dot_iq2_xxs_q8_1_grid(up,vector+block*8,block,iqs,grid);
  }
  for(int off=4;off;off/=2){a+=__shfl_down(a,off,8);b+=__shfl_down(b,off,8);}
  if(lane==0)hidden[slot*inter+row]=ggml_cuda_op_swiglu_ds4_single(a,b,limit);
 }
}
inline hipError_t launch_gufo(const uint64_t * pointers,const uint8_t * formats,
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
 compact_gate_up_gufo<<<dim3((inter+127)/128,routes),256,0,stream>>>(pointers,formats,ids,
 static_cast<const block_q8_1*>(w.q8_input),w.hidden,dim,inter,routes,routes,experts,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128,0,stream>>>(w.hidden,static_cast<block_q8_1*>(w.q8_hidden),inter,routes,inter);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_q2_k_four_rows<16><<<dim3((dim+15)/16,routes),128,0,stream>>>(pointers+2*experts,formats,ids,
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
inline hipError_t launch_q1_gufo(const uint64_t * pointers,const uint8_t * formats,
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
 ds41_iq1::quantize_rows<<<(dim+127)/128,128,0,stream>>>(input,static_cast<block_q8_1*>(w.q8_input),dim,1,dim);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 compact_gate_up_gufo<<<dim3((inter+127)/128,routes),256,0,stream>>>(pointers,formats,ids,
 static_cast<const block_q8_1*>(w.q8_input),w.hidden,dim,inter,routes,1,experts,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128,0,stream>>>(w.hidden,static_cast<block_q8_1*>(w.q8_hidden),inter,routes,inter);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_q2_k_four_rows<16><<<dim3((dim+15)/16,routes),128,0,stream>>>(pointers+2*experts,formats,ids,
 static_cast<const block_q8_1*>(w.q8_hidden),output,inter,dim,routes,routes,experts,output_stride,routing);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 return ds41_fp4::launch(pointers,formats,ids,input,routing,output,w.routed,
 w.native_activation,w.native_hidden,w.native_quantized,w.native_output,
 dim,inter,routes,experts,output_stride,limit,stream);
}
}
