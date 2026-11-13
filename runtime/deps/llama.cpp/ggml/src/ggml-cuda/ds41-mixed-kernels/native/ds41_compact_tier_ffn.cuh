#pragma once
// Compact-tier expert execution reuses ggml IQ1_S / IQ2_XXS / Q2_K dots.
// Format1 = IQ1_S for all three projections; format16 = existing IQ2/Q2.
// Callers provide ready-only, owned descriptors; no loading or publication here.
#include "ds41_mixed_ffn.cuh"

namespace ds41_compact_tier {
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
static __global__ void initialize(float *output,const uint8_t *formats,
        const int32_t *ids,int dim,int routes,int experts,int64_t stride,bool iq1_enabled) {
    const int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=routes*dim)return;
    const int slot=index/dim,expert=ids[slot];
    const bool valid=expert>=0&&expert<experts&&(formats[expert]==16||(iq1_enabled&&formats[expert]==1));
    output[slot*stride+index%dim]=valid?0.f:__uint_as_float(0x7fc00000u);
}
// Q8 scratch and hidden sizes follow the existing mixed Workspace. Each
// route has an expanded input row, or all routes reuse input row zero.
inline hipError_t launch(const uint64_t *pointers,const uint8_t *formats,
        const int32_t *ids,const float *input,const float *routing,float *output,
        ds41_mixed::Workspace w,int dim,int inter,int routes,int input_rows,int experts,
        int64_t output_stride,float limit,hipStream_t stream,bool iq1_enabled) {
    if(!pointers||!formats||!ids||!input||!routing||!output||!w.q8_input||!w.q8_hidden||
       !w.hidden||dim<256||dim>8192||dim%256||inter<256||inter>8192||inter%256||
       routes<1||routes>72||(input_rows!=1&&input_rows!=routes)||experts<1||
       output_stride<dim||!std::isfinite(limit)||limit<=0) return hipErrorInvalidValue;
    initialize<<<(routes*dim+255)/256,256,0,stream>>>(output,formats,ids,dim,routes,experts,output_stride,iq1_enabled);
    auto error=hipGetLastError(); if(error!=hipSuccess)return error;
    ds41_iq1::quantize_rows<<<dim3((dim+127)/128,input_rows),128,0,stream>>>(
        input,static_cast<block_q8_1 *>(w.q8_input),dim,input_rows,dim);
    error=hipGetLastError(); if(error!=hipSuccess)return error;
    ds41_mixed::compact_gate_up<<<dim3((inter+3)/4,routes),128,0,stream>>>(
        pointers,formats,ids,static_cast<const block_q8_1 *>(w.q8_input),w.hidden,
        dim,inter,routes,input_rows,experts,limit);
    error=hipGetLastError(); if(error!=hipSuccess)return error;
    if(iq1_enabled) {
        iq1_gate_up<<<dim3((inter+3)/4,routes),128,0,stream>>>(pointers,formats,ids,
            static_cast<const block_q8_1 *>(w.q8_input),w.hidden,
            dim,inter,routes,input_rows,experts,limit);
        error=hipGetLastError(); if(error!=hipSuccess)return error;
    }
    ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128,0,stream>>>(
        w.hidden,static_cast<block_q8_1 *>(w.q8_hidden),inter,routes,inter);
    error=hipGetLastError(); if(error!=hipSuccess)return error;
    ds41_iq1::route_q2_k_four_rows<16><<<dim3((dim+15)/16,routes),128,0,stream>>>(
        pointers+2*experts,formats,ids,static_cast<const block_q8_1 *>(w.q8_hidden),
        output,inter,dim,routes,routes,experts,output_stride,routing);
    error=hipGetLastError(); if(error!=hipSuccess)return error;
    if(iq1_enabled) {
        ds41_iq1::route_gemv<1><<<dim3((dim+3)/4,routes),128,0,stream>>>(
            pointers+2*experts,formats,ids,static_cast<const block_q8_1 *>(w.q8_hidden),
            output,inter,dim,routes,routes,experts,output_stride,routing);
        error=hipGetLastError();
    }
    return error;
}
} // namespace ds41_compact_tier
