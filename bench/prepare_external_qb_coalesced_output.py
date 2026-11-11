#!/usr/bin/env python3
"""Compile-only typed/coalesced output control for the traced fixed Q_B tile."""
import argparse,difflib,hashlib,json,pathlib,shutil,subprocess,time,re
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--device',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();old=a.device.resolve();p=a.output.resolve();p.mkdir(exist_ok=False);plan=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for f,h in plan['pins'].items():assert sha(pathlib.Path(f))==h
up=pathlib.Path.home()/'.cache/ds41-external/rocm_wmma_gemm';inc=p/'include';shutil.copytree(up/'rocm_wmma_gemm/include',inc);kernel=inc/'rocm_wmma_gemm/kernel/kernel.hpp';before=kernel.read_text();s=before;head=s.index('__device__ __forceinline__ void gemm_impl(');pos=s.rfind('         int      is_aligned>',0,head);assert pos>=0;s=s[:pos]+s[pos:].replace('         int      is_aligned>','         int      is_aligned, class Output = T, bool CoalescedOutput = false>',1);start=s.index('__device__ __forceinline__ void gemm_impl(');pos=s.index('    T* __restrict__ C,',start);s=s[:pos]+s[pos:].replace('    T* __restrict__ C,','    Output* __restrict__ C,',1)
s=s.replace('    if constexpr(use_single_buffer)\n    {\n        // One row', '    if constexpr(use_single_buffer && !CoalescedOutput)\n    {\n        // One row',1);assert 'use_single_buffer && !CoalescedOutput'in s
start=s.index('        shared_to_global_store<LAYOUT_C,');end=s.index('            store_c(C, static_cast<unsigned>(M) * static_cast<unsigned>(N));',start)+len('            store_c(C, static_cast<unsigned>(M) * static_cast<unsigned>(N));');oldstore=s[start:end];alias=oldstore[:oldstore.index('            store_c(')].strip();s=s[:start]+'''        using OriginalStore = '''+alias+''';
        using Store = std::conditional_t<std::is_same<Output,T>::value, OriginalStore,
            bf16_from_float_store<transfer_m,transfer_n,c_pad>>;
        Store store_c(C, static_cast<unsigned>(M) * static_cast<unsigned>(N));'''+s[end:]
extra='''
// Output type is independent of the unchanged F32 accumulator fragments.
// Only the col-major F32 -> canonical BF16 epilogue is added.
template<int BM,int BN,int PAD> struct bf16_from_float_store {
 __hip_bfloat16*output;
 __device__ __forceinline__ bf16_from_float_store(__hip_bfloat16*p,unsigned):output(p){}
 __device__ __forceinline__ void store(float*buf,int row0,int col0,int M,int N,int tid){
  static_assert(BM%4==0 && (BM+PAD)%2==0);
  for(int index=4*tid;index<BM*BN;index+=4*blockDim.x){
   const int row=index%BM,col=index/BM,gr=row0+row,gc=col0+col;
   if(gc>=N || gr>=M)continue;
   const float2 a=*reinterpret_cast<const float2*>(buf+col*(BM+PAD)+row);
   const float2 b=*reinterpret_cast<const float2*>(buf+col*(BM+PAD)+row+2);
   const float values[4]={a.x,a.y,b.x,b.y};uint16_t halves[4];
#pragma unroll
   for(int j=0;j<4;++j){const uint32_t u=__float_as_uint(values[j]);halves[j]=uint16_t((u+0x7fffu+((u>>16)&1u))>>16);}
   auto*dst=reinterpret_cast<uint16_t*>(output)+size_t(gc)*M+gr;
   if(gr+3<M && (M&3)==0 && (gr&3)==0)*reinterpret_cast<uint2*>(dst)=make_uint2(uint32_t(halves[0])|(uint32_t(halves[1])<<16),uint32_t(halves[2])|(uint32_t(halves[3])<<16));
   else {
#pragma unroll
    for(int j=0;j<4;++j)if(gr+j<M)dst[j]=halves[j];
   }
  }
 }
};
'''
anchor='namespace rocm_wmma_gemm\n{';assert s.count(anchor)==1;s=s.replace(anchor,anchor+extra,1);kernel.write_text(s);(p/'kernel-header.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),s.splitlines(True),fromfile='upstream/kernel.hpp',tofile='private/kernel.hpp')))
source='''#include <rocm_wmma_gemm/kernel/kernel.hpp>
using namespace rocm_wmma_gemm;
__global__ __launch_bounds__(256) void coalesced_qb_f32(float*out,const __hip_bfloat16*w,const __hip_bfloat16*x,int M,int N,int K){
 gemm_impl<float,__hip_bfloat16,m_layout::col_major,m_layout::row_major,m_layout::col_major,8,1,1,6,4,1,8,256,0,float,true>(out,w,x,M,N,K);
}
__global__ __launch_bounds__(256) void coalesced_qb_bf16(__hip_bfloat16*out,const __hip_bfloat16*w,const __hip_bfloat16*x,int M,int N,int K){
 gemm_impl<float,__hip_bfloat16,m_layout::col_major,m_layout::row_major,m_layout::col_major,8,1,1,6,4,1,8,256,0,__hip_bfloat16,true>(out,w,x,M,N,K);
}
extern "C" void launch_external_qb_coalesced_f32(float*out,const __hip_bfloat16*w,const __hip_bfloat16*x,hipStream_t stream){coalesced_qb_f32<<<5632,256,0,stream>>>(out,w,x,32768,2048,1280);}
extern "C" void launch_external_qb_coalesced_bf16(__hip_bfloat16*out,const __hip_bfloat16*w,const __hip_bfloat16*x,hipStream_t stream){coalesced_qb_bf16<<<5632,256,0,stream>>>(out,w,x,32768,2048,1280);}
''';(p/'kernel.cu').write_text(source);cmd=plan['compile'].copy();cmd=[v.replace(str(up/'rocm_wmma_gemm/include'),str(inc)).replace(str(old/'kernel.cu'),str(p/'kernel.cu')).replace(str(old/'kernel.s'),str(p/'kernel.s'))for v in cmd]
(p/'plan.json').write_text(json.dumps({'compile':cmd,'source_pins':{str(f):sha(f)for f in [p/'kernel.cu',kernel,p/'kernel-header.diff',up/'LICENSE']},'upstream_pins':plan['pins'],'scope':'same fixed128x96K64 tile, same runtime dimensions, LDS operands and F32 accumulator; existing chunked C staging reused within same32256B LDS; optional output BF16 RNE fused into coalesced store; no geometry/precision/model change','LDS_C_stage_proof':{'pitch_F32':130,'columns_per_group':48,'bytes':130*48*4,'available':32256,'groups':2},'gates':['No private/spills, same32256LDS, original BF16-input/F32-accumulator WMMA schedule; inspect extra output barriers and store widths.','Before timing, F32-coalesced and BF16-coalesced promoted outputs must be full bitexact to unchanged original F32-GEMM+canonical BF16 conversion, independent FP64 and all guards/immutability.','Charge original MXFP8/BF16 conversions and final graph F32 promotion in all arms; BF16 output may omit only the now-internal output conversion and F32 scratch.','Single paired complete-adapter control including vendor and original external, >=1.20x best vendor required. No performance claim from static counts or prior per-wave tail.'],'GPU_execution':False},indent=2)+'\n');t=time.monotonic()
with(p/'compile.log').open('w')as log:res=subprocess.run(cmd,cwd=p,stdout=log,stderr=subprocess.STDOUT,timeout=60)
(p/'compile-result.json').write_text(json.dumps({'returncode':res.returncode,'seconds':time.monotonic()-t,'GPU_execution':False},indent=2)+'\n');print(p,flush=True);raise SystemExit(res.returncode)
