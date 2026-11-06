// Private compile/resource gate only. Original IQ2 arithmetic; no host launcher.
#include "dequantize.cuh"
#include "qwen4exp-common.cuh"
using ring_v16s=short __attribute__((ext_vector_type(16)));
using ring_v8f=float __attribute__((ext_vector_type(8)));
namespace {
constexpr int RING_PNT=128,RING_BM=128,RING_BN=128,RING_LS=40;
__device__ __forceinline__ unsigned ring_acquire(unsigned*p){return __hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);}
__device__ __forceinline__ void ring_local_release(){__builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local");__builtin_amdgcn_wave_barrier();}
__device__ __forceinline__ void ring_drain(){asm volatile("s_waitcnt lgkmcnt(0)":::"memory");}
__device__ __forceinline__ bool ring_wait(unsigned*counter,unsigned target,unsigned*abort,unsigned*status){
 unsigned failed=0;if((threadIdx.x&31)==0){unsigned spins=0;while(ring_acquire(counter)<target){if(ring_acquire(abort)){failed=1;break;}if(++spins==(1u<<20)){__hip_atomic_fetch_or(abort,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);atomicOr(status+blockIdx.x,1u);failed=1;break;}asm volatile("s_sleep 0");}if(ring_acquire(abort))failed=1;}
 unsigned broadcast=__shfl(failed,0,32);
 __builtin_amdgcn_wave_barrier();
 __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup","local");
 return broadcast==0;
}
__device__ __forceinline__ void ring_fill_weights(const uint8_t*g,const uint8_t*u,int arows,int ks,int ptid,uint16_t*ag,uint16_t*au){
#pragma unroll
 for(int ri=0;ri<4;++ri){const int row=ptid/4+ri*32,il=ptid&3;
#pragma unroll
  for(int role=0;role<2;++role){uint16_t values[8]={};if(row<arows){
   const auto*block=reinterpret_cast<const block_iq2_xxs*>((role?u:g)+size_t(row)*(5120/256)*sizeof(block_iq2_xxs))+ks/8;
   const uint16_t*q=block->qs+4*(ks&7);const uint32_t q0=uint32_t(q[0])|uint32_t(q[1])<<16,q1=uint32_t(q[2])|uint32_t(q[3])<<16;
   const auto*grid=reinterpret_cast<const uint8_t*>(iq2xxs_grid+((q0>>(8*il))&255));const uint8_t signs=ksigns_iq2xs[(q1>>(7*il))&127];
   const float d=float(block->d)*(0.5f+(q1>>28))*0.25f;
#pragma unroll
   for(int j=0;j<8;++j)values[j]=q4x_f2bf(d*grid[j]*(signs&kmask_iq2xs[j]?-1.f:1.f));
  }*reinterpret_cast<uint4*>((role?au:ag)+row*RING_LS+il*8)=__builtin_bit_cast(uint4,values);}
 }
}
}
// Each CTA owns distinct128channel gate/up encoded tiles/output planes and
// its ncols source-ID segment; X is shared, matching the canonical fixture.
extern "C" __global__ __launch_bounds__(384,1)
void compact_gu_async_weight_ring_probe(const uint8_t*g,const uint8_t*u,const uint16_t*x,const int*ids,
 float*out_g,float*out_u,int ncols,int arows,unsigned*status){
 __shared__ __align__(16) uint16_t ag[2*RING_BM*RING_LS],au[2*RING_BM*RING_LS],bs[2*RING_BN*RING_LS];
 __shared__ unsigned arrived[2],ready[2],retired[2],ba[2],br[2],abort;
 const int tid=threadIdx.x,lane=tid&31;
 if(tid==0){for(int s=0;s<2;++s)arrived[s]=ready[s]=retired[s]=ba[s]=br[s]=0;abort=0;}
 __syncthreads();
 g+=size_t(blockIdx.x)*RING_BM*(5120/256)*sizeof(block_iq2_xxs);u+=size_t(blockIdx.x)*RING_BM*(5120/256)*sizeof(block_iq2_xxs);
 ids+=size_t(blockIdx.x)*ncols;
 out_g+=size_t(blockIdx.x)*RING_BM*RING_BN;out_u+=size_t(blockIdx.x)*RING_BM*RING_BN;
 if(tid<RING_PNT){const int pw=tid/32;
#pragma unroll 1
  for(int ks=0;ks<5120/32;++ks){const int s=ks%2;const unsigned generation=ks/2+1;
   if(!ring_wait(retired+s,8*(generation-1),&abort,status))break;
   ring_fill_weights(g,u,arows,ks,tid,ag+s*RING_BM*RING_LS,au+s*RING_BM*RING_LS);
   ring_drain();ring_local_release();if(lane==0)__hip_atomic_fetch_add(arrived+s,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);
   if(pw==0){if(!ring_wait(arrived+s,4*generation,&abort,status))break;ring_local_release();if(lane==0)__hip_atomic_store(ready+s,generation,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);}
  }
 }else{
  // These128 accumulator words never live in the producer branch.
  ring_v8f cg[2][4],cu[2][4];
#pragma unroll
  for(int i=0;i<2;++i)
#pragma unroll
   for(int j=0;j<4;++j){cg[i][j]=ring_v8f{};cu[i][j]=ring_v8f{};}
  const int cw=(tid-RING_PNT)/32,wm=cw%4,wn=cw/4,r=lane&15;
  const int ctid=tid-RING_PNT,brow=ctid/2,bcol=(ctid&1)*16;
  const int bid=brow<ncols?ids[brow]:-1;
  uint4 nextlo=make_uint4(0,0,0,0),nexthi=nextlo;
  if(bid>=0){const uint16_t*p=x+size_t(bid)*5120+bcol;nextlo=*reinterpret_cast<const uint4*>(p);nexthi=*reinterpret_cast<const uint4*>(p+8);}
  int source[4];
#pragma unroll
  for(int j=0;j<4;++j){int row=wn*64+j*16+r;source[j]=row<ncols?ids[row]:-1;}
#pragma unroll 1
  for(int ks=0;ks<5120/32;++ks){const int s=ks%2;const unsigned generation=ks/2+1;
   if(!ring_wait(br+s,8*(generation-1),&abort,status))break;
   *reinterpret_cast<uint4*>(bs+s*RING_BN*RING_LS+brow*RING_LS+bcol)=nextlo;
   *reinterpret_cast<uint4*>(bs+s*RING_BN*RING_LS+brow*RING_LS+bcol+8)=nexthi;
   ring_drain();ring_local_release();if(lane==0)__hip_atomic_fetch_add(ba+s,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);
   if(!ring_wait(ba+s,8*generation,&abort,status))break;
   if(!ring_wait(ready+s,generation,&abort,status))break;
   // Keep next unique B packet in registers while current LDS operands compute.
   nextlo=make_uint4(0,0,0,0);nexthi=nextlo;
   if(ks+1<5120/32&&bid>=0){const uint16_t*p=x+size_t(bid)*5120+(ks+1)*32+bcol;nextlo=*reinterpret_cast<const uint4*>(p);nexthi=*reinterpret_cast<const uint4*>(p+8);}

#pragma unroll 1
   for(int kk=0;kk<32;kk+=16){ring_v16s bf[4];
#pragma unroll
    for(int j=0;j<4;++j)if(wn*64+j*16<ncols){const uint16_t*p=bs+s*RING_BN*RING_LS+(wn*64+j*16+r)*RING_LS+kk;bf[j]=__builtin_bit_cast(ring_v16s,(uint4[2]){*reinterpret_cast<const uint4*>(p),*reinterpret_cast<const uint4*>(p+8)});}
#pragma unroll
    for(int i=0;i<2;++i){const int off=s*RING_BM*RING_LS+(wm*32+i*16+r)*RING_LS+kk;
     const ring_v16s gf=__builtin_bit_cast(ring_v16s,(uint4[2]){*reinterpret_cast<const uint4*>(ag+off),*reinterpret_cast<const uint4*>(ag+off+8)});
     const ring_v16s uf=__builtin_bit_cast(ring_v16s,(uint4[2]){*reinterpret_cast<const uint4*>(au+off),*reinterpret_cast<const uint4*>(au+off+8)});
#pragma unroll
     for(int j=0;j<4;++j)if(wn*64+j*16<ncols){cg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf[j],gf,cg[i][j]);cu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf[j],uf,cu[i][j]);}
    }
   }
   ring_drain();ring_local_release();if(lane==0){__hip_atomic_fetch_add(br+s,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);__hip_atomic_fetch_add(retired+s,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);}
  }
#pragma unroll
  for(int i=0;i<2;++i)
#pragma unroll
   for(int j=0;j<4;++j)
#pragma unroll
    for(int e=0;e<8;++e){int row=wm*32+i*16+r,col=wn*64+j*16+2*e+(lane>>4);if(row<arows&&col<ncols){out_g[size_t(col)*RING_BM+row]=cg[i][j][e];out_u[size_t(col)*RING_BM+row]=cu[i][j][e];}}
 }
}
