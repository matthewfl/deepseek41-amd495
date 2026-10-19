// Adapted from Lucebox mix-wmma-moe.cu, commit5da14bb; see
// third_party/lucebox/README.md and preserved Apache2.0/MIT licenses.
// Changes: BF16 WMMA, per-expert pointer tables, direct route gathering,
// native FP4/E8M0 and uniform FP2S decoding, and BF16 output.
#include <hip/hip_runtime.h>
#include "native_kernels.cuh"

namespace {
using V8=__attribute__((__vector_size__(8*sizeof(float)))) float;
using H16=__attribute__((__vector_size__(16*sizeof(_Float16)))) _Float16;
__device__ H16 frag(const unsigned short *p) {
  union {H16 f;uint4 u[2];} v;
  v.u[0]=*reinterpret_cast<const uint4*>(p);
  v.u[1]=*reinterpret_cast<const uint4*>(p+8);
  return v.f;
}
__device__ unsigned short bf16(float value) {
  unsigned bits=__float_as_uint(value);
  if ((bits&0x7fffffff)>0x7f800000) return (bits>>16)|0x40;
  bits+=0x7fff+((bits>>16)&1);
  return bits>>16;
}

template<int Bits,int BN>
__global__ __launch_bounds__(256) void project(
 const unsigned long long *wp,const unsigned long long *sp,
 const unsigned short *x,const int2 *tiles,const int *bounds,const int *ids,
 unsigned short *out,int n,int k,int divisor) {
  constexpr int BM=128,BK=64,Stride=72,NF=BN/32;
  const int2 tile=tiles[blockIdx.y];
  const int expert=tile.x,r0=tile.y,last=min(r0+BN,bounds[expert+1]);
  const auto *w=reinterpret_cast<const unsigned char*>(wp[expert]);
  const auto *sc=reinterpret_cast<const unsigned char*>(sp[expert]);
  const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
  const int wm=(wave>>1)*32,wn=(wave&1)*(BN/2),sub=lane&15,hi=lane>>4;
  const int m0=blockIdx.x*BM;
  __shared__ __align__(16) unsigned short sw[BM*Stride];
  __shared__ __align__(16) unsigned short sx[BN*Stride];
  V8 acc[2][NF]={};
  constexpr float levels[8]={0,.5f,1,1.5f,2,3,4,6};
  for(int kb=0;kb<k;kb+=BK) {
    const int row=tid/2,group=(kb/32)+(tid&1);
    float scale0=0,scale1=0;
    if constexpr(Bits==4) scale0=ds41::gpu::scale8(sc[std::size_t(m0+row)*(k/32)+group]);
    else {
      const auto *block=w+(std::size_t(m0+row)*(k/32)+group)*10;
      const unsigned a=block[8],b=block[9];
      scale0=ds41::gpu::fp8(a&127)*.5f*(a&128?-1:1);
      scale1=ds41::gpu::fp8(b&127)*.5f*(b&128?-1:1);
    }
    #pragma unroll
    for(int j=0;j<32;++j) {
      float value;
      if constexpr(Bits==4) {
        const unsigned byte=w[std::size_t(m0+row)*(k/2)+group*16+j/2];
        const unsigned code=(byte>>(4*(j&1)))&15;
        value=(code&8?-levels[code&7]:levels[code&7])*scale0;
      } else {
        const auto *block=w+(std::size_t(m0+row)*(k/32)+group)*10;
        const int code=(block[j/4]>>(2*(j&3)))&3;
        value=float(code-1)*(j<16?scale0:scale1);
      }
      sw[row*Stride+(tid&1)*32+j]=bf16(value);
    }
    #pragma unroll
    for(int slot=tid;slot<BN*(BK/8);slot+=256) {
      const int row=slot/(BK/8),col=(slot%(BK/8))*8;
      uint4 values=make_uint4(0,0,0,0);
      if(r0+row<last) {
        const int input=ids[r0+row]/divisor;
        values=*reinterpret_cast<const uint4*>(x+std::size_t(input)*k+kb+col);
      }
      *reinterpret_cast<uint4*>(sx+row*Stride+col)=values;
    }
    __syncthreads();
    #pragma unroll
    for(int ks=0;ks<BK;ks+=16) {
      H16 a[2],b[NF];
      #pragma unroll
      for(int i=0;i<2;++i)a[i]=frag(sw+(wm+i*16+sub)*Stride+ks);
      #pragma unroll
      for(int j=0;j<NF;++j)if(r0+wn+j*16<last)b[j]=frag(sx+(wn+j*16+sub)*Stride+ks);
      #pragma unroll
      for(int i=0;i<2;++i)
        #pragma unroll
        for(int j=0;j<NF;++j)if(r0+wn+j*16<last)
          acc[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i],b[j],acc[i][j]);
    }
    __syncthreads();
  }
  #pragma unroll
  for(int j=0;j<NF;++j) {
    const int route=r0+wn+j*16+sub;
    if(route>=last)continue;
    const int id=ids[route];
    #pragma unroll
    for(int i=0;i<2;++i)
      #pragma unroll
      for(int v=0;v<8;++v) {
        const int column=m0+wm+i*16+2*v+hi;
        out[std::size_t(id)*n+column]=bf16(acc[i][j][v]);
      }
  }
}
}
extern "C" __attribute__((visibility("default")))
int ds41_routed_wmma(const void *wp,const void *sp,const void *x,const void *tiles,
 const void *bounds,const void *ids,void *out,int n,int k,int tile_count,
 int divisor,int bits,int bn,hipStream_t stream) {
 if(!wp||!sp||!x||!tiles||!bounds||!ids||!out||n<=0||n%128||k<=0||k%64||tile_count<=0||tile_count>65535||divisor<1)return hipErrorInvalidValue;
 dim3 grid(n/128,tile_count),block(256);
 #define LAUNCH(B,N) project<B,N><<<grid,block,0,stream>>>(static_cast<const unsigned long long*>(wp),static_cast<const unsigned long long*>(sp),static_cast<const unsigned short*>(x),static_cast<const int2*>(tiles),static_cast<const int*>(bounds),static_cast<const int*>(ids),static_cast<unsigned short*>(out),n,k,divisor)
 if(bits==4&&bn==64){LAUNCH(4,64);}
 else if(bits==4&&bn==128){LAUNCH(4,128);}
 else if(bits==2&&bn==64){LAUNCH(2,64);}
 else if(bits==2&&bn==128){LAUNCH(2,128);}
 else return hipErrorInvalidValue;
 return hipGetLastError();
}
