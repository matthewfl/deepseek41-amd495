// COMPILE-ONLY architectural resource probe. No host launcher or production hook.
// Same canonical IQ2->BF16 and ascending K16 GU math, pitch40/two banks.
#include "dequantize.cuh"
#include "qwen4exp-common.cuh"
using probe_v16s=short __attribute__((ext_vector_type(16)));
using probe_v8f=float __attribute__((ext_vector_type(8)));
namespace {
constexpr int PNT=128, BM=128, BN=128, LS=40;
__device__ __forceinline__ void fill_bank(const uint8_t *g,const uint8_t *u,
 const uint16_t *x,const int *ids,int K,int ncols,int arows,int ks,int ptid,
 uint16_t *ag,uint16_t *au,uint16_t *b) {
#pragma unroll
 for(int ri=0;ri<4;++ri){
  const int row=ptid/4+ri*32,il=ptid&3;
#pragma unroll
  for(int role=0;role<2;++role){
   uint16_t values[8]={};
   if(row<arows){
    const auto *block=reinterpret_cast<const block_iq2_xxs *>((role?u:g)+size_t(row)*(K/256)*sizeof(block_iq2_xxs))+ks/8;
    const uint16_t *q=block->qs+4*(ks&7);
    const uint32_t q0=uint32_t(q[0])|uint32_t(q[1])<<16,q1=uint32_t(q[2])|uint32_t(q[3])<<16;
    const auto *grid=reinterpret_cast<const uint8_t *>(iq2xxs_grid+((q0>>(8*il))&255));
    const uint8_t signs=ksigns_iq2xs[(q1>>(7*il))&127];
    const float d=float(block->d)*(0.5f+(q1>>28))*0.25f;
#pragma unroll
    for(int j=0;j<8;++j)values[j]=q4x_f2bf(d*grid[j]*(signs&kmask_iq2xs[j]?-1.f:1.f));
   }
   *reinterpret_cast<uint4 *>((role?au:ag)+row*LS+il*8)=__builtin_bit_cast(uint4,values);
  }
 }
#pragma unroll
 for(int i=0;i<4;++i){
  const int packet=ptid+i*PNT,row=packet/4;
  const int src=row<ncols?ids[row]:-1;
  const uint4 value=src>=0?*reinterpret_cast<const uint4 *>(x+size_t(src)*K+ks*32+(packet&3)*8):make_uint4(0,0,0,0);
  *reinterpret_cast<uint4 *>(b+row*LS+(packet&3)*8)=value;
 }
}
}
extern "C" __global__ __launch_bounds__(384,1)
void compact_gu_wave_specialized_probe(const uint8_t *g,const uint8_t *u,
 const uint16_t *x,const int *ids,float *out_g,float *out_u,int ncols,int arows) {
 constexpr int K=5120;
 __shared__ __align__(16) uint16_t ag[2*BM*LS],au[2*BM*LS],b[2*BN*LS];
 const int tid=threadIdx.x;
 const bool producer=tid<PNT;
 // Straight common-barrier loop first: no undef, register-allocation hints,
 // per-role barriers, special metadata or resource clamps.
 probe_v8f cg[2][4],cu[2][4];
#pragma unroll
 for(int i=0;i<2;++i)
#pragma unroll
  for(int j=0;j<4;++j){cg[i][j]=probe_v8f{};cu[i][j]=probe_v8f{};}
 if(producer)fill_bank(g,u,x,ids,K,ncols,arows,0,tid,ag,au,b);
 __syncthreads();
 for(int ks=0;ks<K/32;++ks){
  const int cur=ks&1,nxt=cur^1;
  if(producer){
   if(ks+1<K/32)fill_bank(g,u,x,ids,K,ncols,arows,ks+1,tid,ag+nxt*BM*LS,au+nxt*BM*LS,b+nxt*BN*LS);
  }else{
   const int ctid=tid-PNT,wave=ctid/32,lane=ctid&31,wm=wave%4,wn=wave/4,r=lane&15;
#pragma unroll 1
   for(int kk=0;kk<32;kk+=16){
    probe_v16s bf[4];
#pragma unroll
    for(int j=0;j<4;++j)if(wn*64+j*16<ncols){
     const uint16_t *p=b+cur*BN*LS+(wn*64+j*16+r)*LS+kk;
     bf[j]=__builtin_bit_cast(probe_v16s,(uint4[2]){*reinterpret_cast<const uint4 *>(p),*reinterpret_cast<const uint4 *>(p+8)});
    }
#pragma unroll
    for(int i=0;i<2;++i){
     const int off=cur*BM*LS+(wm*32+i*16+r)*LS+kk;
     const probe_v16s gf=__builtin_bit_cast(probe_v16s,(uint4[2]){*reinterpret_cast<const uint4 *>(ag+off),*reinterpret_cast<const uint4 *>(ag+off+8)});
     const probe_v16s uf=__builtin_bit_cast(probe_v16s,(uint4[2]){*reinterpret_cast<const uint4 *>(au+off),*reinterpret_cast<const uint4 *>(au+off+8)});
#pragma unroll
     for(int j=0;j<4;++j)if(wn*64+j*16<ncols){
      cg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf[j],gf,cg[i][j]);
      cu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf[j],uf,cu[i][j]);
     }
    }
   }
  }
  // Every thread reaches the same lexical barrier on all160 iterations.
  // It proves next-bank publication AND retirement of current-bank reads.
  __syncthreads();
 }
 if(!producer){
  const int ctid=tid-PNT,wave=ctid/32,lane=ctid&31,wm=wave%4,wn=wave/4;
#pragma unroll
  for(int i=0;i<2;++i)
#pragma unroll
   for(int j=0;j<4;++j)
#pragma unroll
    for(int e=0;e<8;++e){
     const int row=wm*32+i*16+(lane&15),col=wn*64+j*16+2*e+(lane>>4);
     if(row<arows&&col<ncols){out_g[size_t(col)*BM+row]=cg[i][j][e];out_u[size_t(col)*BM+row]=cu[i][j][e];}
    }
 }
}
