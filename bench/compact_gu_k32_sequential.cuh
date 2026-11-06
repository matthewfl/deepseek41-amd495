// Private fixed BK32 single-projection compact control. Included after original mmb.cu.
#if defined(__gfx1151__) || !defined(__HIP_DEVICE_COMPILE__)
namespace {
template<bool UP>
__global__ void __launch_bounds__(256,1) compact_k32_sequential(
 const uint8_t *weight,size_t expert_bytes,const uint16_t *x,float *output,uint16_t *hidden,bool store_f32,
 const int32_t *src,const int32_t *dst,const int32_t *bounds,const uint32_t *desc,
 int M,int K,float limit,const float *gate_plane) {
 constexpr int STRIDE=40,BK=32,BM=128,BN=128;
 __shared__ __align__(16) uint16_t A[BM*STRIDE],B[BN*STRIDE];
 const uint32_t descriptor=desc[blockIdx.y];if(descriptor==UINT32_MAX)return;
 const int expert=descriptor&65535,tile=descriptor>>16,r0=bounds[expert]+tile*BN,count=bounds[expert+1]-r0;
 const int m0=blockIdx.x*BM,arows=M-m0;
 if(!weight){mmb_invalid_expert_tile<BM,BN,false>(output,hidden,store_f32,dst,r0,count,M,m0);return;}
 const auto *w=weight+size_t(expert)*expert_bytes+size_t(m0)*mmb_row_bytes<32+GGML_TYPE_IQ2_XXS>(K);
 const int tid=threadIdx.x,lane=tid&31,wave=tid>>5,wm=wave%4,wn=wave/4;
 const size_t rowbytes=mmb_row_bytes<32+GGML_TYPE_IQ2_XXS>(K);
 uint2 raw[2];half scales[2];uint4 bx[2];int brow[2];
#pragma unroll
 for(int i=0;i<2;++i){const int c=tid+i*256,n=c/4;brow[i]=n<count?src[r0+n]:-1;}
 auto load=[&](int ks){
#pragma unroll
  for(int i=0;i<2;++i){const int row=tid/4+i*64;
   if(row<arows){const auto *v=reinterpret_cast<const block_iq2_xxs*>(w+size_t(row)*rowbytes)+ks/8;
    const uint16_t *q=v->qs+4*(ks&7);
    raw[i]=make_uint2(uint32_t(q[0])|(uint32_t(q[1])<<16),uint32_t(q[2])|(uint32_t(q[3])<<16));
    if((ks&7)==0)scales[i]=v->d;
   }else{raw[i]=make_uint2(0,0);if((ks&7)==0)scales[i]=half(0);}
   const int c=tid+i*256,col=(c%4)*8;
   bx[i]=brow[i]<0?make_uint4(0,0,0,0):*reinterpret_cast<const uint4*>(x+size_t(brow[i])*K+ks*BK+col);
  }
 };
 auto publish=[&](){
#pragma unroll
  for(int i=0;i<2;++i){const int row=tid/4+i*64,il=tid&3;const auto q=raw[i];
   const uint4 selectors=iq2_selector_grid[(q.x>>(8*il))&255],signs=iq2_selector_sign[(q.y>>(7*il))&127];
   const float d=float(scales[i])*(0.5f+(q.y>>28))*0.25f;
   const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16),hi=uint32_t(q4x_f2bf(d*43.f));
   uint4 packet;packet.x=__builtin_amdgcn_perm(hi,lo,selectors.x)^signs.x;packet.y=__builtin_amdgcn_perm(hi,lo,selectors.y)^signs.y;
   packet.z=__builtin_amdgcn_perm(hi,lo,selectors.z)^signs.z;packet.w=__builtin_amdgcn_perm(hi,lo,selectors.w)^signs.w;
   *reinterpret_cast<uint4*>(A+row*STRIDE+il*8)=packet;
   const int c=tid+i*256;*reinterpret_cast<uint4*>(B+(c/4)*STRIDE+(c%4)*8)=bx[i];
  }
 };
 v8f acc[2][4];bool active[4];
#pragma unroll
 for(int j=0;j<4;++j)active[j]=wn*64+j*16<count;
#pragma unroll
 for(int i=0;i<2;++i)for(int j=0;j<4;++j)acc[i][j]=v8f{};
 load(0);publish();__syncthreads();
 const int stages=K/BK;
 for(int ks=0;ks<stages;++ks){if(ks+1<stages)load(ks+1);
#pragma unroll
  for(int kk=0;kk<BK;kk+=16){
   v16s b[4];const int r=lane&15;
#pragma unroll
   for(int j=0;j<4;++j)if(active[j]){const auto *p=B+(wn*64+j*16+r)*STRIDE+kk;b[j]=__builtin_bit_cast(v16s,(uint4[2]){*reinterpret_cast<const uint4*>(p),*reinterpret_cast<const uint4*>(p+8)});}
#pragma unroll
   for(int i=0;i<2;++i){const auto *p=A+(wm*32+i*16+r)*STRIDE+kk;const v16s a=__builtin_bit_cast(v16s,(uint4[2]){*reinterpret_cast<const uint4*>(p),*reinterpret_cast<const uint4*>(p+8)});
#pragma unroll
    for(int j=0;j<4;++j)if(active[j])acc[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],a,acc[i][j]);
   }
  }
  __syncthreads();if(ks+1<stages)publish();__syncthreads();
 }
 float *stg=reinterpret_cast<float*>(B)+wave*256;
 auto drow=[&](int n){return n<count?dst[r0+n]:-1;};
#pragma unroll
 for(int i=0;i<2;++i){const int ml=wm*32+i*16;
#pragma unroll
  for(int j=0;j<4;++j){if(ml<arows&&active[j]){v8f value;
#pragma unroll
   for(int e=0;e<8;++e){if constexpr(UP){const int row=drow(wn*64+j*16+2*e+(lane>>4));const float g=row<0?0.f:gate_plane[size_t(row)*M+m0+ml+(lane&15)];value[e]=ggml_cuda_op_swiglu_ds4_single(g,acc[i][j][e],limit);}else value[e]=acc[i][j][e];}
   mmb_store_tile(value,stg,output,hidden,store_f32,M,drow,wn*64+j*16,m0+ml,lane);
  }else{__syncthreads();__syncthreads();}}
 }
}
} // anonymous namespace
// Force both module kernels to exist without invoking/initializing a backend.
extern "C" const void *ds41_compact_k32_gate_function(){return reinterpret_cast<const void*>(compact_k32_sequential<false>);}
extern "C" const void *ds41_compact_k32_up_function(){return reinterpret_cast<const void*>(compact_k32_sequential<true>);}
#endif
