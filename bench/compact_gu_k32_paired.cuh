// Private paired BK32 one-bank residency control; included after original mmb.cu.
#if defined(__gfx1151__) || !defined(__HIP_DEVICE_COMPILE__)
namespace {
__global__ void __launch_bounds__(256,1) compact_k32_paired(
 const uint8_t *gate_weight,const uint8_t *up_weight,
 const void *const *gate_pointers,const void *const *up_pointers,
 size_t expert_bytes,const uint16_t *x,float *output,uint16_t *hidden,bool store_f32,
 const int32_t *src,const int32_t *dst,const int32_t *bounds,const uint32_t *desc,
 int M,int K,float limit,const uint8_t *formats) {
 constexpr int STRIDE=40,BK=32,BM=128,BN=128;
 __shared__ __align__(16) uint16_t A[BM*STRIDE],U[BM*STRIDE],B[BN*STRIDE];
 const uint32_t descriptor=desc[blockIdx.y];if(descriptor==UINT32_MAX)return;
 const int expert=descriptor&65535,tile=descriptor>>16,r0=bounds[expert]+tile*BN,count=bounds[expert+1]-r0;
 if(formats&&formats[expert]!=16)return;
 const int m0=blockIdx.x*BM,arows=M-m0;
 const uint8_t *weight=gate_pointers?static_cast<const uint8_t*>(gate_pointers[expert]):gate_weight+size_t(expert)*expert_bytes;
 const uint8_t *up=up_pointers?static_cast<const uint8_t*>(up_pointers[expert]):up_weight+size_t(expert)*expert_bytes;
 if(!weight||!up){mmb_invalid_expert_tile<BM,BN,false>(output,hidden,store_f32,dst,r0,count,M,m0);return;}
 const auto *w=weight+size_t(m0)*mmb_row_bytes<32+GGML_TYPE_IQ2_XXS>(K);
 const auto *uw=up+size_t(m0)*mmb_row_bytes<32+GGML_TYPE_IQ2_XXS>(K);
 const int tid=threadIdx.x,lane=tid&31,wave=tid>>5,wm=wave%4,wn=wave/4;
 const size_t rowbytes=mmb_row_bytes<32+GGML_TYPE_IQ2_XXS>(K);
 uint2 raw[2],uraw[2];half scales[2],uscales[2];uint4 bx[2];int brow[2];
#pragma unroll
 for(int i=0;i<2;++i){const int c=tid+i*256,n=c/4;brow[i]=n<count?src[r0+n]:-1;}
 auto load=[&](int ks){
#pragma unroll
  for(int i=0;i<2;++i){const int row=tid/4+i*64;
   if(row<arows){const auto *v=reinterpret_cast<const block_iq2_xxs*>(w+size_t(row)*rowbytes)+ks/8;
    const uint16_t *q=v->qs+4*(ks&7);
    raw[i]=make_uint2(uint32_t(q[0])|(uint32_t(q[1])<<16),uint32_t(q[2])|(uint32_t(q[3])<<16));
    const auto *uv=reinterpret_cast<const block_iq2_xxs*>(uw+size_t(row)*rowbytes)+ks/8;
    const uint16_t *uq=uv->qs+4*(ks&7);
    uraw[i]=make_uint2(uint32_t(uq[0])|(uint32_t(uq[1])<<16),uint32_t(uq[2])|(uint32_t(uq[3])<<16));
    if((ks&7)==0){scales[i]=v->d;uscales[i]=uv->d;}
   }else{raw[i]=uraw[i]=make_uint2(0,0);if((ks&7)==0)scales[i]=uscales[i]=half(0);}
   const int c=tid+i*256,col=(c%4)*8;
   bx[i]=brow[i]<0?make_uint4(0,0,0,0):*reinterpret_cast<const uint4*>(x+size_t(brow[i])*K+ks*BK+col);
  }
 };
 auto publish=[&](){
#pragma unroll
  for(int i=0;i<2;++i){const int row=tid/4+i*64,il=tid&3;
   auto decode=[&](uint2 q,half scale,uint16_t *tile){
   const uint4 selectors=iq2_selector_grid[(q.x>>(8*il))&255],signs=iq2_selector_sign[(q.y>>(7*il))&127];
   const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
   const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16),hi=uint32_t(q4x_f2bf(d*43.f));
   uint4 packet;packet.x=__builtin_amdgcn_perm(hi,lo,selectors.x)^signs.x;packet.y=__builtin_amdgcn_perm(hi,lo,selectors.y)^signs.y;
   packet.z=__builtin_amdgcn_perm(hi,lo,selectors.z)^signs.z;packet.w=__builtin_amdgcn_perm(hi,lo,selectors.w)^signs.w;
   *reinterpret_cast<uint4*>(tile+row*STRIDE+il*8)=packet;
   };
   decode(raw[i],scales[i],A);decode(uraw[i],uscales[i],U);
   const int c=tid+i*256;*reinterpret_cast<uint4*>(B+(c/4)*STRIDE+(c%4)*8)=bx[i];
  }
 };
 v8f accg[2][4],accu[2][4];bool active[4];
#pragma unroll
 for(int j=0;j<4;++j)active[j]=wn*64+j*16<count;
#pragma unroll
 for(int i=0;i<2;++i)for(int j=0;j<4;++j)accg[i][j]=accu[i][j]=v8f{};
 load(0);publish();__syncthreads();
 const int stages=K/BK;
 for(int ks=0;ks<stages;++ks){if(ks+1<stages)load(ks+1);
#pragma unroll 1
  for(int kk=0;kk<BK;kk+=16){
   v16s b[4];const int r=lane&15;
#pragma unroll
   for(int j=0;j<4;++j)if(active[j]){const auto *p=B+(wn*64+j*16+r)*STRIDE+kk;b[j]=__builtin_bit_cast(v16s,(uint4[2]){*reinterpret_cast<const uint4*>(p),*reinterpret_cast<const uint4*>(p+8)});}
#pragma unroll
   for(int i=0;i<2;++i){const int off=(wm*32+i*16+r)*STRIDE+kk;
    const auto *p=A+off,*upacket=U+off;
    const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*reinterpret_cast<const uint4*>(p),*reinterpret_cast<const uint4*>(p+8)});
    const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*reinterpret_cast<const uint4*>(upacket),*reinterpret_cast<const uint4*>(upacket+8)});
#pragma unroll
    for(int j=0;j<4;++j)if(active[j]){
     accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
     accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);
    }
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
   for(int e=0;e<8;++e)value[e]=ggml_cuda_op_swiglu_ds4_single(accg[i][j][e],accu[i][j][e],limit);
   mmb_store_tile(value,stg,output,hidden,store_f32,M,drow,wn*64+j*16,m0+ml,lane);
  }else{__syncthreads();__syncthreads();}}
 }
}
} // anonymous namespace
// Address-taking emits one fixed module kernel without starting a backend.
extern "C" const void *ds41_compact_k32_paired_function(){return reinterpret_cast<const void*>(compact_k32_paired);}
#endif
