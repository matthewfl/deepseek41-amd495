#pragma once
// Full one-token mixed expert FFN boundary, not a projection adapter.
// Format1 = IQ1_S throughout;16 = IQ2_XXS gate/up +Q2_K down;4 = nativeFP4.
// All six source addresses and one format byte form ONE immutable version.
#include "ds41_iq1_projection.cuh"
#include "ds41_native_fp4_ffn.cuh"
#include "../../unary.cuh"

namespace ds41_mixed {
struct Workspace {
    void * q8_input;       // dim/32 * sizeof(block_q8_1)
    void * q8_hidden;      // routes*inter/32 * sizeof(block_q8_1)
    float * gate;          // routes*inter
    float * up;            // routes*inter
    float * hidden;        // routes*inter; all skipped slots explicitly zero
    uint64_t * routed;     // 6*routes
    unsigned short * native_activation; // dim
    unsigned short * native_hidden;     // routes*inter
    unsigned short * native_quantized;  // routes*inter
    unsigned short * native_output;     // routes*dim
};
// One 16-byte-aligned caller allocation suffices; every field extent is a
// multiple of16 for qualified geometry. Returns0 for unsupported dimensions.
inline size_t workspace_bytes(int dim,int inter,int routes) {
 if(dim<256||dim>8192||dim%256||inter<256||inter>8192||inter%256||routes<1||routes>32)return 0;
 return size_t(dim/32)*36 + size_t(routes)*inter/32*36 +
 size_t(3)*routes*inter*sizeof(float) + size_t(6)*routes*sizeof(uint64_t) +
 size_t(dim)*2 + size_t(2)*routes*inter*2 + size_t(routes)*dim*2;
}
inline Workspace workspace_from_buffer(void * allocation,int dim,int inter,int routes) {
 Workspace w{};
 if(!allocation||!workspace_bytes(dim,inter,routes)||reinterpret_cast<uintptr_t>(allocation)%16)return w;
 auto *p=static_cast<uint8_t*>(allocation);
 w.q8_input=p;p+=size_t(dim/32)*36;
 w.q8_hidden=p;p+=size_t(routes)*inter/32*36;
 w.gate=reinterpret_cast<float*>(p);p+=size_t(routes)*inter*4;
 w.up=reinterpret_cast<float*>(p);p+=size_t(routes)*inter*4;
 w.hidden=reinterpret_cast<float*>(p);p+=size_t(routes)*inter*4;
 w.routed=reinterpret_cast<uint64_t*>(p);p+=size_t(6)*routes*8;
 w.native_activation=reinterpret_cast<unsigned short*>(p);p+=size_t(dim)*2;
 w.native_hidden=reinterpret_cast<unsigned short*>(p);p+=size_t(routes)*inter*2;
 w.native_quantized=reinterpret_cast<unsigned short*>(p);p+=size_t(routes)*inter*2;
 w.native_output=reinterpret_cast<unsigned short*>(p);
 return w;
}
static __global__ void cold_glu(const float * gate,const float * up,float * hidden,
 const uint8_t * formats,const int32_t * ids,const float * routing,
 int inter,int routes,int experts,float limit) {
 int index=blockIdx.x*blockDim.x+threadIdx.x;
 if(index>=routes*inter)return;
 int slot=index/inter,expert=ids[slot];
 if(expert<0||expert>=experts||formats[expert]!=16) {
   hidden[index]=0.f;return;
 }
 hidden[index]=ggml_cuda_op_swiglu_ds4_single(gate[index],up[index],limit);
}
// Compact experts keep their independently owned IQ2 gate/up payloads. Fuse
// the two projections and activation, interleaving independent dot products to
// expose instruction-level parallelism and reuse the same Q8 input fetches.
// Each accumulation and warp reduction retains the unfused operation's order.
static __global__ void compact_gate_up(const uint64_t * pointers,
 const uint8_t * formats,const int32_t * ids,const block_q8_1 * input,
 float * hidden,int dim,int inter,int routes,int input_rows,int experts,float limit) {
 const int row=blockIdx.x*4+threadIdx.x/32,slot=blockIdx.y,lane=threadIdx.x%32;
 if(row>=inter||slot>=routes)return;
 const int expert=ids[slot];
 if(expert<0||expert>=experts||formats[expert]!=16) {
   if(lane==0)hidden[slot*inter+row]=0.f;
   return;
 }
 const size_t offset=size_t(row)*(dim/256)*sizeof(block_iq2_xxs);
 const auto *gate=reinterpret_cast<const uint8_t*>(pointers[expert])+offset;
 const auto *up=reinterpret_cast<const uint8_t*>(pointers[experts+expert])+offset;
 const auto *vector=input+(slot%input_rows)*(dim/32);
 float a=0.f,b=0.f;
 for(int segment=lane;segment<dim/32;segment+=32) {
   const int block=segment/8,iqs=2*(segment%8);
   a+=vec_dot_iq2_xxs_q8_1(gate,vector+block*8,block,iqs);
   b+=vec_dot_iq2_xxs_q8_1(up,vector+block*8,block,iqs);
 }
 a=warp_reduce_sum<32>(a);b=warp_reduce_sum<32>(b);
 if(lane==0)hidden[slot*inter+row]=ggml_cuda_op_swiglu_ds4_single(a,b,limit);
}
static __global__ void iq1_gate_up(const uint64_t *pointers, const uint8_t *formats,
        const int32_t *ids, const block_q8_1 *input, float *hidden,
        int dim, int inter, int routes, int input_rows, int experts, float limit) {
    const int row=blockIdx.x*4+threadIdx.x/32, slot=blockIdx.y, lane=threadIdx.x%32;
    if (row>=inter || slot>=routes) return;
    const int expert=ids[slot];
    if (expert<0 || expert>=experts || formats[expert]!=1) return;
    const size_t offset=size_t(row)*(dim/256)*sizeof(block_iq1_s);
    const auto *gate=reinterpret_cast<const uint8_t *>(pointers[expert])+offset;
    const auto *up=reinterpret_cast<const uint8_t *>(pointers[experts+expert])+offset;
    const auto *vector=input+(slot%input_rows)*(dim/32);
    float a=0.f,b=0.f;
    for (int segment=lane;segment<dim/32;segment+=32) {
        const int block=segment/8, iqs=segment%8;
        a+=vec_dot_iq1_s_q8_1(gate,vector+block*8,block,iqs);
        b+=vec_dot_iq1_s_q8_1(up,vector+block*8,block,iqs);
    }
    a=warp_reduce_sum<32>(a); b=warp_reduce_sum<32>(b);
    if (!lane) hidden[slot*inter+row]=ggml_cuda_op_swiglu_ds4_single(a,b,limit);
}
static __global__ void initialize_output(float * output,const uint8_t * formats,
 const int32_t * ids,int dim,int routes,int experts,int64_t stride) {
 int index=blockIdx.x*blockDim.x+threadIdx.x;
 if(index>=routes*dim)return;
 int slot=index/dim,expert=ids[slot];
 // Invalid/uncovered versions become visible NaNs rather than silently omitted
 // experts. Valid cold and hot slots are overwritten by their selected kernel.
 bool valid=expert>=0&&expert<experts&&(formats[expert]==1||formats[expert]==4||formats[expert]==16);
 output[slot*stride+index%dim]=valid?0.f:__uint_as_float(0x7fc00000u);
}
inline hipError_t launch(const uint64_t * pointers,const uint8_t * formats,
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
 compact_gate_up<<<dim3((inter+3)/4,routes),128,0,stream>>>(pointers,formats,ids,
 static_cast<const block_q8_1*>(w.q8_input),w.hidden,dim,inter,routes,1,experts,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 iq1_gate_up<<<dim3((inter+3)/4,routes),128,0,stream>>>(pointers,formats,ids,
 static_cast<const block_q8_1*>(w.q8_input),w.hidden,dim,inter,routes,1,experts,limit);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128,0,stream>>>(w.hidden,static_cast<block_q8_1*>(w.q8_hidden),inter,routes,inter);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_q2_k_four_rows<16><<<dim3((dim+15)/16,routes),128,0,stream>>>(pointers+2*experts,formats,ids,
 static_cast<const block_q8_1*>(w.q8_hidden),output,inter,dim,routes,routes,experts,output_stride,routing);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 ds41_iq1::route_gemv<1><<<dim3((dim+3)/4,routes),128,0,stream>>>(pointers+2*experts,formats,ids,
 static_cast<const block_q8_1*>(w.q8_hidden),output,inter,dim,routes,routes,experts,output_stride,routing);
 error=hipGetLastError();if(error!=hipSuccess)return error;
 return ds41_fp4::launch(pointers,formats,ids,input,routing,output,w.routed,
 w.native_activation,w.native_hidden,w.native_quantized,w.native_output,
 dim,inter,routes,experts,output_stride,limit,stream);
}
}
