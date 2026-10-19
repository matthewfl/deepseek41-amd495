// Isolated gate/up sharing screen; slower than the serving kernel in tested
// configurations. This copy preserves the unchanged baseline specializations
// for exact cross-library checks. It is not used by serving bindings.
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

__device__ unsigned short fp4_bits(unsigned code,unsigned scale) {
  const unsigned m=code&7,sign=(code&8)<<12;
  if(!m && scale!=255)return sign;
  const unsigned base=m<2?m*0x3f00u:(m+252u)*64u;
  const int result=int(base)+(int(scale)-127)*128;
  if(result>=128&&result<0x7f80&&scale!=255)return unsigned(result)|sign;
  return bf16(__uint_as_float((base|sign)<<16)*ds41::gpu::scale8(scale));
}
__device__ unsigned short fp2_scale_bits(unsigned meta) {
  const unsigned value=meta&127,e=value>>3,m=value&7;
  if(value==127)return 0x7fc0;
  const unsigned bits=e?((e+119)<<7)|(m<<4):bf16(float(m)*(1.0f/1024));
  return bits|((meta&128)<<8);
}
__device__ unsigned pick(unsigned t0,unsigned t1,unsigned codes) {
  return __builtin_amdgcn_perm(t1,t0,codes*0x202u+0x01000100u);
}

// Reuse the FP2 permute selection for pairs of FP4 values. Build the eight
// magnitudes once per 32-value scale block instead of decoding 32 scalar codes.
struct Fp4Lut {unsigned t0,t1,t2,t3;};
__device__ __forceinline__ Fp4Lut fp4_lut(unsigned scale) {
  return {unsigned(fp4_bits(0,scale))|(unsigned(fp4_bits(1,scale))<<16),
          unsigned(fp4_bits(2,scale))|(unsigned(fp4_bits(3,scale))<<16),
          unsigned(fp4_bits(4,scale))|(unsigned(fp4_bits(5,scale))<<16),
          unsigned(fp4_bits(6,scale))|(unsigned(fp4_bits(7,scale))<<16)};
}
__device__ __forceinline__ unsigned fp4_pair(unsigned byte,unsigned scale,const Fp4Lut& lut) {
  if(scale==255)return unsigned(fp4_bits(byte&15,scale))|(unsigned(fp4_bits(byte>>4,scale))<<16);
  unsigned codes=(byte&3)|((byte&0x30)<<12);
  unsigned lo=pick(lut.t0,lut.t1,codes),hi=pick(lut.t2,lut.t3,codes);
  unsigned mask=((byte&4)?0xffffu:0)|((byte&64)?0xffff0000u:0);
  return ((lo&~mask)|(hi&mask))^(((byte&8)<<12)|((byte&128)<<24));
}
__global__ void fp4_pair_probe(unsigned *out,unsigned *reference) {
  unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
  unsigned byte=index&255,scale=index>>8;
  out[index]=fp4_pair(byte,scale,fp4_lut(scale));
  reference[index]=unsigned(fp4_bits(byte&15,scale))|(unsigned(fp4_bits(byte>>4,scale))<<16);
}

struct Raw { uint4 codes;unsigned meta; };
template<int Bits>
__device__ __forceinline__ Raw load_raw(const unsigned char *w,const unsigned char *sc,
                                      std::size_t row,int groups,int group) {
  Raw value;
  if constexpr(Bits==4) {
    value.codes=*reinterpret_cast<const uint4*>(w+row*(groups*16)+group*16);
    value.meta=sc[row*groups+group];
  } else {
    const auto *raw=reinterpret_cast<const unsigned short*>(w+(row*groups+group)*10);
    value.codes=make_uint4(unsigned(raw[0])|(unsigned(raw[1])<<16),
                          unsigned(raw[2])|(unsigned(raw[3])<<16),0,0);
    value.meta=raw[4];
  }
  return value;
}

template<int Bits,int BN,bool Pair=false,bool GateUp=false,int BM=128>
__global__ __launch_bounds__(BM*2) void project(
 const unsigned long long *wp,const unsigned long long *sp,
 const unsigned short *x,const int2 *tiles,const int *bounds,const int *ids,
 unsigned short *out,int n,int k,int divisor,const int *actual_tiles=nullptr,
 const unsigned long long *wp_up=nullptr,const unsigned long long *sp_up=nullptr,
 unsigned short *out_up=nullptr) {
  constexpr int BK=64,Stride=72,NF=BN/32,Threads=BM*2;
  if(actual_tiles&&int(blockIdx.y)>=*actual_tiles)return;
  const int2 tile=tiles[blockIdx.y];
  const int expert=tile.x,r0=tile.y,last=min(r0+BN,bounds[expert+1]);
  const auto *w=reinterpret_cast<const unsigned char*>(wp[expert]);
  const auto *sc=reinterpret_cast<const unsigned char*>(sp[expert]);
  const int tid=threadIdx.x,lane=tid&31,wave=tid>>5;
  const int wm=(wave>>1)*32,wn=(wave&1)*(BN/2),sub=lane&15,hi=lane>>4;
  const int m0=blockIdx.x*BM;
  __shared__ __align__(16) unsigned short sw[BM*Stride];
  __shared__ __align__(16) unsigned short sx[BN*Stride];
  __shared__ __align__(16) unsigned short sw_up[GateUp?BM*Stride:1];
  V8 acc[2][NF]={};
  V8 acc_up[2][NF]={};
  const int decode_row=tid/2,decode_half=tid&1;
  Raw raw=load_raw<Bits>(w,sc,std::size_t(m0+decode_row),k/32,decode_half);
  const unsigned char *w_up=nullptr,*sc_up=nullptr;
  Raw raw_up{};
  if constexpr(GateUp) {
    static_assert(Bits==4&&Pair,"gate/up probe uses native paired FP4");
    w_up=reinterpret_cast<const unsigned char*>(wp_up[expert]);
    sc_up=reinterpret_cast<const unsigned char*>(sp_up[expert]);
    raw_up=load_raw<4>(w_up,sc_up,std::size_t(m0+decode_row),k/32,decode_half);
  }
  constexpr int Loads=BN*(BK/8)/Threads;
  const unsigned short *source[Loads];
  int lds[Loads];bool live[Loads];uint4 values[Loads];
  #pragma unroll
  for(int i=0;i<Loads;++i) {
    const int slot=tid+i*Threads,row=slot/(BK/8),col=(slot%(BK/8))*8;
    live[i]=r0+row<last;
    const int input=live[i]?ids[r0+row]/divisor:0;
    source[i]=x+std::size_t(input)*k+col;
    lds[i]=row*Stride+col;
    values[i]=live[i]?*reinterpret_cast<const uint4*>(source[i]):make_uint4(0,0,0,0);
  }
  for(int kb=0;kb<k;kb+=BK) {
    const int row=tid/2,group=(kb/32)+(tid&1);
    auto *dest=reinterpret_cast<unsigned*>(sw+row*Stride+(tid&1)*32);
    if constexpr(Bits==4) {
      const unsigned scale=raw.meta;
      const unsigned words[4]={raw.codes.x,raw.codes.y,raw.codes.z,raw.codes.w};
      if constexpr(Pair) {
        const Fp4Lut lut=fp4_lut(scale);
        #pragma unroll
        for(int p=0;p<16;++p) {
          const unsigned byte=(words[p/4]>>(8*(p&3)))&255;
          dest[p]=fp4_pair(byte,scale,lut);
        }
      } else {
        #pragma unroll
        for(int p=0;p<16;++p) {
          const unsigned byte=(words[p/4]>>(8*(p&3)))&255;
          dest[p]=unsigned(fp4_bits(byte&15,scale))|(unsigned(fp4_bits(byte>>4,scale))<<16);
        }
      }
    } else {
      const unsigned words[2]={raw.codes.x,raw.codes.y};
      const unsigned meta=raw.meta;
      #pragma unroll
      for(int half=0;half<2;++half) {
        const unsigned scale=fp2_scale_bits((meta>>(8*half))&255);
        const unsigned twice=(scale&0x7fff)?scale+128:scale;
        const unsigned t0=(scale^0x8000u)|((scale&0x8000u)<<16);
        const unsigned t1=scale|(twice<<16);
        #pragma unroll
        for(int p=0;p<8;++p) {
          const unsigned pair=(words[half]>>(4*p))&15;
          dest[half*8+p]=pick(t0,t1,(pair&3)|((pair>>2)<<16));
        }
      }
    }
    if constexpr(GateUp) {
      auto *up_dest=reinterpret_cast<unsigned*>(sw_up+row*Stride+(tid&1)*32);
      const Fp4Lut lut=fp4_lut(raw_up.meta);
      const unsigned words[4]={raw_up.codes.x,raw_up.codes.y,raw_up.codes.z,raw_up.codes.w};
      #pragma unroll
      for(int p=0;p<16;++p) {
        const unsigned byte=(words[p/4]>>(8*(p&3)))&255;
        up_dest[p]=fp4_pair(byte,raw_up.meta,lut);
      }
    }
    #pragma unroll
    for(int i=0;i<Loads;++i)*reinterpret_cast<uint4*>(sx+lds[i])=values[i];
    __syncthreads();
    // Stage the next global reads while the matrix instructions consume LDS.
    if(kb+BK<k) {
      raw=load_raw<Bits>(w,sc,std::size_t(m0+decode_row),k/32,(kb+BK)/32+decode_half);
      if constexpr(GateUp)
        raw_up=load_raw<4>(w_up,sc_up,std::size_t(m0+decode_row),k/32,(kb+BK)/32+decode_half);
      #pragma unroll
      for(int i=0;i<Loads;++i)if(live[i])
        values[i]=*reinterpret_cast<const uint4*>(source[i]+kb+BK);
    }
    #pragma unroll
    for(int ks=0;ks<BK;ks+=16) {
      const H16 a0=frag(sw+(wm+sub)*Stride+ks);
      const H16 a1=frag(sw+(wm+16+sub)*Stride+ks);
      H16 up0{},up1{};
      if constexpr(GateUp) {
        up0=frag(sw_up+(wm+sub)*Stride+ks);
        up1=frag(sw_up+(wm+16+sub)*Stride+ks);
      }
      #pragma unroll
      for(int j=0;j<NF;++j)if(r0+wn+j*16<last) {
        const H16 b=frag(sx+(wn+j*16+sub)*Stride+ks);
        acc[0][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0,b,acc[0][j]);
        acc[1][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1,b,acc[1][j]);
        if constexpr(GateUp) {
          acc_up[0][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(up0,b,acc_up[0][j]);
          acc_up[1][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(up1,b,acc_up[1][j]);
        }
      }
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
        if constexpr(GateUp)out_up[std::size_t(id)*n+column]=bf16(acc_up[i][j][v]);
      }
  }
}

__global__ void build_tiles(const int *bounds,const unsigned long long *active,
                           int experts,int bn,int2 *tiles,int *total) {
  __shared__ int scan[1024];
  const int e=threadIdx.x;
  int count=0,first=0;
  if(e<experts&&(!active||active[e])) {
    first=bounds[e];count=(bounds[e+1]-first+bn-1)/bn;
  }
  scan[e]=count;
  for(int offset=1;offset<1024;offset*=2) {
    __syncthreads();
    const int value=e>=offset?scan[e-offset]:0;
    __syncthreads();
    scan[e]+=value;
  }
  __syncthreads();
  const int start=scan[e]-count;
  for(int i=0;i<count;++i)tiles[start+i]=make_int2(e,first+i*bn);
  if(e==1023)*total=scan[e];
}
__global__ void decode_input(const unsigned char *values,const unsigned char *scales,
                             unsigned short *out,int count) {
  const int index=blockIdx.x*256+threadIdx.x;
  if(index<count)out[index]=bf16(ds41::gpu::fp8(values[index])*ds41::gpu::scale8(scales[index/32]));
}
}
extern "C" __attribute__((visibility("default")))
int ds41_routed_build_tiles(const void *bounds,const void *active,int experts,int bn,
                            void *tiles,void *count,hipStream_t stream) {
  if(!bounds||!tiles||!count||experts<1||experts>1024||(bn!=64&&bn!=128&&bn!=256))return hipErrorInvalidValue;
  build_tiles<<<1,1024,0,stream>>>(static_cast<const int*>(bounds),static_cast<const unsigned long long*>(active),experts,bn,static_cast<int2*>(tiles),static_cast<int*>(count));
  return hipGetLastError();
}
extern "C" __attribute__((visibility("default")))
int ds41_routed_decode_input(const void *values,const void *scales,void *out,int count,hipStream_t stream) {
  if(!values||!scales||!out||count<1||count%32)return hipErrorInvalidValue;
  decode_input<<<(unsigned(count)+255u)/256u,256,0,stream>>>(static_cast<const unsigned char*>(values),static_cast<const unsigned char*>(scales),static_cast<unsigned short*>(out),count);
  return hipGetLastError();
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
 else if(bits==4&&bn==256){LAUNCH(4,256);}
 else if(bits==2&&bn==64){LAUNCH(2,64);}
 else if(bits==2&&bn==128){LAUNCH(2,128);}
 else if(bits==2&&bn==256){LAUNCH(2,256);}
 else return hipErrorInvalidValue;
 return hipGetLastError();
}

extern "C" __attribute__((visibility("default")))
int ds41_routed_wmma_dynamic(const void *wp,const void *sp,const void *x,const void *tiles,
 const void *bounds,const void *ids,void *out,const void *actual,int n,int k,int tile_count,
 int divisor,int bits,int bn,hipStream_t stream) {
 if(!wp||!sp||!x||!tiles||!bounds||!ids||!out||!actual||n<=0||n%128||k<=0||k%64||tile_count<=0||tile_count>65535||divisor<1)return hipErrorInvalidValue;
 dim3 grid(n/128,tile_count),block(256);
 #define DYNAMIC(B,N) project<B,N><<<grid,block,0,stream>>>(static_cast<const unsigned long long*>(wp),static_cast<const unsigned long long*>(sp),static_cast<const unsigned short*>(x),static_cast<const int2*>(tiles),static_cast<const int*>(bounds),static_cast<const int*>(ids),static_cast<unsigned short*>(out),n,k,divisor,static_cast<const int*>(actual))
 if(bits==4&&bn==64){DYNAMIC(4,64);}
 else if(bits==4&&bn==128){DYNAMIC(4,128);}
 else if(bits==4&&bn==256){DYNAMIC(4,256);}
 else if(bits==2&&bn==64){DYNAMIC(2,64);}
 else if(bits==2&&bn==128){DYNAMIC(2,128);}
 else if(bits==2&&bn==256){DYNAMIC(2,256);}
 else return hipErrorInvalidValue;
 return hipGetLastError();
}

extern "C" __attribute__((visibility("default")))
int ds41_routed_wmma_dynamic_pair(const void *wp,const void *sp,const void *x,const void *tiles,
 const void *bounds,const void *ids,void *out,const void *actual,int n,int k,int tile_count,
 int divisor,int bits,int bn,hipStream_t stream) {
 if(!wp||!sp||!x||!tiles||!bounds||!ids||!out||!actual||n<=0||n%128||k<=0||k%64||tile_count<=0||tile_count>65535||divisor<1)return hipErrorInvalidValue;
 dim3 grid(n/128,tile_count),block(256);
 #undef DYNAMIC
 #define DYNAMIC_PAIR(B,N) project<B,N,true><<<grid,block,0,stream>>>(static_cast<const unsigned long long*>(wp),static_cast<const unsigned long long*>(sp),static_cast<const unsigned short*>(x),static_cast<const int2*>(tiles),static_cast<const int*>(bounds),static_cast<const int*>(ids),static_cast<unsigned short*>(out),n,k,divisor,static_cast<const int*>(actual))
 if(bits==4&&bn==64){DYNAMIC_PAIR(4,64);}
 else if(bits==4&&bn==128){DYNAMIC_PAIR(4,128);}
 else if(bits==4&&bn==256){DYNAMIC_PAIR(4,256);}
 else if(bits==2&&bn==64){DYNAMIC_PAIR(2,64);}
 else if(bits==2&&bn==128){DYNAMIC_PAIR(2,128);}
 else if(bits==2&&bn==256){DYNAMIC_PAIR(2,256);}
 else return hipErrorInvalidValue;
 return hipGetLastError();
}

extern "C" __attribute__((visibility("default")))
int ds41_fp4_pair_probe(unsigned *out,unsigned *reference,hipStream_t stream) {
  if(!out||!reference)return hipErrorInvalidValue;
  fp4_pair_probe<<<256,256,0,stream>>>(out,reference);
  return int(hipGetLastError());
}

// Isolated gate/up sharing candidate; not selected by serving bindings.
extern "C" __attribute__((visibility("default")))
int ds41_routed_gate_up_pair(const void *wp,const void *sp,const void *wp_up,const void *sp_up,
 const void *x,const void *tiles,const void *bounds,const void *ids,void *out,void *out_up,
 const void *actual,int n,int k,int tile_count,int divisor,int bn,int bm,hipStream_t stream) {
 if(!wp||!sp||!wp_up||!sp_up||!x||!tiles||!bounds||!ids||!out||!out_up||!actual||
    n<=0||n%128||k<=0||k%64||tile_count<=0||tile_count>65535||divisor<1||
    (bm!=64&&bm!=128))return hipErrorInvalidValue;
 dim3 grid(n/bm,tile_count),block(bm*2);
 #define GATE_UP(N,M) project<4,N,true,true,M><<<grid,block,0,stream>>>(static_cast<const unsigned long long*>(wp),static_cast<const unsigned long long*>(sp),static_cast<const unsigned short*>(x),static_cast<const int2*>(tiles),static_cast<const int*>(bounds),static_cast<const int*>(ids),static_cast<unsigned short*>(out),n,k,divisor,static_cast<const int*>(actual),static_cast<const unsigned long long*>(wp_up),static_cast<const unsigned long long*>(sp_up),static_cast<unsigned short*>(out_up))
 if(bn==64&&bm==128){GATE_UP(64,128);}
 else if(bn==128&&bm==128){GATE_UP(128,128);}
 else if(bn==64&&bm==64){GATE_UP(64,64);}
 else if(bn==128&&bm==64){GATE_UP(128,64);}
 else return hipErrorInvalidValue;
 return hipGetLastError();
}
