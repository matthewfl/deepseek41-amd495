#pragma once
#include "ds41_batched_mixed_ffn.cuh"
#include "../../../ggml-ds41-ffn-cohort.h"
// Typed cohort exact static-two/three compact microtiles; native/other
// multiplicities use existing kernels. Includes grouping/fallback costs.
namespace ds41_grouped_ffn {
struct Triple { int expert; int slot[3]; int count; };
static_assert(sizeof(Triple)==GGML_DS41_FFN_COHORT_GROUP_BYTES);
static __global__ void groups(const int *ids,const uint8_t *formats,int *fallback,
                              Triple *triples,int routes,int experts) {
 const int tid=threadIdx.x;
 __shared__ int count_groups;
 if(tid==0)count_groups=0;
 for(int slot=tid;slot<routes;slot+=blockDim.x)fallback[slot]=ids[slot];
 for(int g=tid;g<routes/2;g+=blockDim.x)triples[g]=Triple{-1,{-1,-1,-1},0};
 __syncthreads();
 if(tid>=routes)return;
 const int expert=ids[tid];
 if(expert<0||expert>=experts||formats[expert]!=16)return;
 Triple descriptor{expert,{-1,-1,-1},0};int count=0;
 for(int slot=0;slot<routes;++slot)if(ids[slot]==expert){
  if(slot<tid)return; // exactly one owner: first route occurrence
  if(count<3)descriptor.slot[count]=slot;
  ++count;
 }
 if(count!=2&&count!=3)return;
 descriptor.count=count;
 const int group=atomicAdd(&count_groups,1); // <=floor(routes/2), no host readback
 triples[group]=descriptor;
 for(int c=0;c<count;++c)fallback[descriptor.slot[c]]=-1;
}

template<int C> static __device__ __forceinline__ void dot(const void *weights,const block_q8_1 *const (&x)[C],
                                          int block,int iqs,float (&acc)[C]) {
 const auto *w=static_cast<const block_iq2_xxs*>(weights)+block;
 uint2 code;memcpy(&code,w->qs+2*iqs,8);int sums[C]={};
#pragma unroll
 for(int k=0;k<4;++k){
  const uint2 grid=reinterpret_cast<const uint2*>(iq2xxs_grid)[(code.x>>(8*k))&255];
  const uint2 signs=ksigns_perm_bits((code.y>>(7*k))&127);
  const int g0=__builtin_amdgcn_perm(0x01010100u-grid.x,grid.x,signs.x|0x03020100u);
  const int g1=__builtin_amdgcn_perm(0x01010100u-grid.y,grid.y,signs.y|0x03020100u);
#pragma unroll
  for(int c=0;c<C;++c){const auto *v=x[c]+block*8;sums[c]=ggml_cuda_dp4a(g0,get_int_b4(v[iqs/2].qs,2*k),sums[c]);sums[c]=ggml_cuda_dp4a(g1,get_int_b4(v[iqs/2].qs,2*k+1),sums[c]);}
 }
#pragma unroll
 for(int c=0;c<C;++c){const auto *v=x[c]+block*8;const int sum=__mul24(sums[c],int(code.y>>27|1))/8;acc[c]+=(__half2float(w->d)*__low2float(v[iqs/2].ds))*sum;}
}
template<int C> static __global__ void gu(const uint64_t *p,const Triple *triples,const block_q8_1 *input,
                           float *hidden,int dim,int inter,int experts,float limit) {
 const Triple triple=triples[blockIdx.y];if(triple.expert<0||triple.count!=C)return;
 const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(row>=inter)return;
 const size_t offset=size_t(row)*(dim/256)*sizeof(block_iq2_xxs);
 const void *gate=reinterpret_cast<const uint8_t*>(p[triple.expert])+offset;
 const void *up=reinterpret_cast<const uint8_t*>(p[experts+triple.expert])+offset;
 const block_q8_1 *x[C];
#pragma unroll
 for(int c=0;c<C;++c)x[c]=input+triple.slot[c]*(dim/32);
 float a[C]={},b[C]={};
 for(int segment=lane;segment<dim/32;segment+=32){dot<C>(gate,x,segment/8,2*(segment%8),a);dot<C>(up,x,segment/8,2*(segment%8),b);}
#pragma unroll
 for(int c=0;c<C;++c){a[c]=warp_reduce_sum<32>(a[c]);b[c]=warp_reduce_sum<32>(b[c]);if(lane==0)hidden[triple.slot[c]*inter+row]=ggml_cuda_op_swiglu_ds4_single(a[c],b[c],limit);}
}
template<int C> static __global__ void down(const uint64_t *p,const Triple *triples,const block_q8_1 *input,
                             float *output,const float *routing,int columns,int rows,int experts) {
 const Triple triple=triples[blockIdx.y];if(triple.expert<0||triple.count!=C)return;
 const int row=(blockIdx.x*4+threadIdx.x/32)*4,lane=threadIdx.x%32;if(row>=rows)return;
 const auto *matrix=reinterpret_cast<const block_q2_K*>(p[2*experts+triple.expert]);
 const block_q8_1 *x[C];
#pragma unroll
 for(int c=0;c<C;++c)x[c]=input+triple.slot[c]*(columns/32);
 float values[C][4]={};
 for(int segment=lane;segment<columns/16;segment+=32){
  const int block=segment/16,iqs=segment%16;
  int u[C][4],sums[C][4];float d8[C][4];
#pragma unroll
  for(int c=0;c<C;++c)for(int j=0;j<4;++j){const int off=4*(iqs/8)+j;u[c][j]=get_int_b4(x[c][block*8+off].qs,iqs%8);d8[c][j]=__low2float(x[c][block*8+off].ds);sums[c][j]=ggml_cuda_dp4a(0x01010101,u[c][j],0);}
#pragma unroll
  for(int r=0;r<4;++r){if(row+r>=rows)continue;const auto &w=matrix[(row+r)*(columns/256)+block];const int v=get_int_b4(w.qs,iqs),off=iqs-iqs%8+(iqs%8)/4;const float2 dm=__half22float2(w.dm);
#pragma unroll
   for(int c=0;c<C;++c){float sd=0,sm=0;
#pragma unroll
    for(int j=0;j<4;++j){const int scale=w.scales[off+2*j],q=(v>>(2*j))&0x03030303;sd+=d8[c][j]*__mul24(ggml_cuda_dp4a(q,u[c][j],0),scale&15);sm+=d8[c][j]*__mul24(scale>>4,sums[c][j]);}
    values[c][r]+=dm.x*sd-dm.y*sm;
   }
  }
 }
#pragma unroll
 for(int c=0;c<C;++c)for(int r=0;r<4;++r){values[c][r]=warp_reduce_sum<32>(values[c][r]);if(lane==0&&row+r<rows)output[triple.slot[c]*rows+row+r]=values[c][r]*routing[triple.slot[c]];}
}
// Current one-query GU arithmetic with one ownership skip BEFORE any writes.
// Grouped slots are never zeroed or recomputed by this fallback launch.
static __global__ void fallback_gu(const uint64_t *p,const uint8_t *formats,
 const int *fallback,const int *original_ids,const block_q8_1 *input,float *hidden,
 int dim,int inter,int routes,int experts,float limit) {
 const int row=blockIdx.x*4+threadIdx.x/32,slot=blockIdx.y,lane=threadIdx.x%32;
 if(row>=inter||slot>=routes)return;
 const int expert=fallback[slot];
 if(expert<0&&original_ids[slot]>=0)return; // owned by a fixed-two/three descriptor
 if(expert<0||expert>=experts||formats[expert]!=16){if(lane==0)hidden[slot*inter+row]=0.f;return;}
 const size_t offset=size_t(row)*(dim/256)*sizeof(block_iq2_xxs);
 const auto *gate=reinterpret_cast<const uint8_t*>(p[expert])+offset;
 const auto *up=reinterpret_cast<const uint8_t*>(p[experts+expert])+offset;
 const auto *vector=input+slot*(dim/32);float a=0,b=0;
 for(int segment=lane;segment<dim/32;segment+=32){const int block=segment/8,iqs=2*(segment%8);a+=vec_dot_iq2_xxs_q8_1(gate,vector+block*8,block,iqs);b+=vec_dot_iq2_xxs_q8_1(up,vector+block*8,block,iqs);}
 a=warp_reduce_sum<32>(a);b=warp_reduce_sum<32>(b);
 if(lane==0)hidden[slot*inter+row]=ggml_cuda_op_swiglu_ds4_single(a,b,limit);
}
inline hipError_t launch(const uint64_t *p,const uint8_t *formats,const int *ids,
 const float *input,const float *routing,float *output,ds41_mixed::Workspace w,
 Triple *triples,int *fallback,int dim,int inter,int routes,int experts,float limit,hipStream_t stream) {
 if(!triples||!fallback||routes<2||routes>72||experts<1||experts>GGML_DS41_FFN_COHORT_MAX_EXPERTS)return hipErrorInvalidValue;
 groups<<<1,128,0,stream>>>(ids,formats,fallback,triples,routes,experts);
 ds41_mixed::initialize_output<<<(routes*dim+255)/256,256,0,stream>>>(output,formats,ids,dim,routes,experts,dim);
 ds41_iq1::quantize_rows<<<dim3((dim+127)/128,routes),128,0,stream>>>(input,(block_q8_1*)w.q8_input,dim,routes,dim);
 fallback_gu<<<dim3((inter+3)/4,routes),128,0,stream>>>(p,formats,fallback,ids,(block_q8_1*)w.q8_input,w.hidden,dim,inter,routes,experts,limit);
 ds41_mixed::iq1_gate_up<<<dim3((inter+3)/4,routes),128,0,stream>>>(p,formats,fallback,(block_q8_1*)w.q8_input,w.hidden,dim,inter,routes,routes,experts,limit);
 gu<2><<<dim3((inter+3)/4,routes/2),128,0,stream>>>(p,triples,(block_q8_1*)w.q8_input,w.hidden,dim,inter,experts,limit);
 gu<3><<<dim3((inter+3)/4,routes/2),128,0,stream>>>(p,triples,(block_q8_1*)w.q8_input,w.hidden,dim,inter,experts,limit);
 ds41_iq1::quantize_rows<<<dim3((inter+127)/128,routes),128,0,stream>>>(w.hidden,(block_q8_1*)w.q8_hidden,inter,routes,inter);
 ds41_iq1::route_q2_k_four_rows<16><<<dim3((dim+15)/16,routes),128,0,stream>>>(p+2*experts,formats,fallback,(block_q8_1*)w.q8_hidden,output,inter,dim,routes,routes,experts,dim,routing);
 ds41_iq1::route_gemv<1><<<dim3((dim+3)/4,routes),128,0,stream>>>(p+2*experts,formats,fallback,(block_q8_1*)w.q8_hidden,output,inter,dim,routes,routes,experts,dim,routing);
 down<2><<<dim3((dim+15)/16,routes/2),128,0,stream>>>(p,triples,(block_q8_1*)w.q8_hidden,output,routing,inter,dim,experts);
 down<3><<<dim3((dim+15)/16,routes/2),128,0,stream>>>(p,triples,(block_q8_1*)w.q8_hidden,output,routing,inter,dim,experts);
 ds41_mixed::prepare_native<<<dim3((dim+127)/128,routes),128,0,stream>>>(p,formats,ids,w.routed,input,w.native_activation,dim,experts,routes);
 routed<4,true><<<dim3((inter+7)/8,routes),128,0,stream>>>(w.routed,w.routed+routes,w.routed+3*routes,w.routed+4*routes,w.native_activation,routing,w.native_hidden,inter,dim,dim,limit);
 ds41_fp4::quantize_hidden<<<(routes*inter+127)/128,128,0,stream>>>(w.native_hidden,w.native_quantized,formats,ids,inter,routes,experts);
 routed<4,false><<<dim3((dim+7)/8,routes),128,0,stream>>>(w.routed+2*routes,nullptr,w.routed+5*routes,nullptr,w.native_quantized,nullptr,w.native_output,dim,inter,inter,0);
 ds41_fp4::copy_outputs<<<(routes*dim+127)/128,128,0,stream>>>(w.native_output,output,formats,ids,dim,routes,experts,dim);
 return hipGetLastError();
}
} // namespace ds41_grouped_ffn
