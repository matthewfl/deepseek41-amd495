#!/usr/bin/env python3
"""One private canonical IQ2 GU wave64 compile; never launches the GPU."""
import argparse,fcntl,hashlib,json,shlex,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--compile',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
entry=next(e for e in json.loads((a.build/'compile_commands.json').read_text()) if e['file'].endswith('/mmb.cu'));original=Path(entry['file']);text=original.read_text()
cut=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16')
prefix=text[:cut]
for unused in ('mmb-q8f16.cuh','mmb-w8a8.cuh','mmb-small-m.cuh'):
 prefix=prefix.replace('#include "'+unused+'"\n','')
unused_store=prefix.index('template <bool DH_F16 = false, typename DRowFn>')
unused_end=prefix.index('// Canonical native E2M1',unused_store)
prefix=prefix[:unused_store]+prefix[unused_end:]
start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,')
end=text.index('\ntemplate <',start+10);helper=text[start:end]
helper=helper.replace('mmb_tile_gemm_glu','wave64_tile_gemm_glu').replace('MMB_NT','W64_NT').replace('tid & 31, wave = tid >> 5','tid & 63, wave = tid >> 6').replace('v8f','v4f').replace('e < 8','e < 4').replace('_bf16_w32','_bf16_w64').replace('W64_NT / 32 * 1024','W64_NT / 64 * 1024').replace('mmb_store_tile(','wave64_store_tile(').replace('2 * e + (lane >> 4)','4 * e + (lane >> 4)')
store=r'''
typedef float v4f __attribute__((ext_vector_type(4)));
constexpr int W64_NT=512;
template<typename DRowFn>
__device__ __forceinline__ void wave64_store_tile(const v4f &acc,float *stg,float *D,uint16_t *Dh,bool store_f32,int M,DRowFn drow,int n_base,int m_base,int lane){
#pragma unroll
 for(int e=0;e<4;e++)stg[(4*e+(lane>>4))*16+(lane&15)]=acc[e];
 __syncthreads();
 const int n=lane>>2,segment=lane&3,dr=drow(n_base+n);
 if(dr>=0){
  const float4 v=*(const float4*)(stg+n*16+segment*4);
  const size_t base=size_t(dr)*M+m_base+segment*4;
  const bool full=m_base+16<=M;
  if(store_f32){if(full && (M&3)==0)*(float4*)(D+base)=v;else{const float values[4]={v.x,v.y,v.z,v.w};for(int k=0;k<4;k++)if(m_base+segment*4+k<M)D[base+k]=values[k];}}
  if(Dh){if(full && (M&3)==0)*(uint2*)(Dh+base)=make_uint2(q4x_pack2(v.x,v.y),q4x_pack2(v.z,v.w));else{const float values[4]={v.x,v.y,v.z,v.w};for(int k=0;k<4;k++)if(m_base+segment*4+k<M)Dh[base+k]=q4x_f2bf(values[k]);}}
 }
 __syncthreads();
}
'''
kernel=r'''
__global__ __launch_bounds__(512,2) void compact_gu64(const uint8_t *Wg,const uint8_t *Wu,size_t expert_bytes,const uint16_t *Xh,float *D,uint16_t *Dh,bool store_f32,const int32_t *src,const int32_t *dst,const int32_t *bounds,const uint32_t *desc,int M,int K,float limit){
 __shared__ __align__(16) uint16_t Ag[128*MMB_LDS_STRIDE],Au[128*MMB_LDS_STRIDE],Bs[128*MMB_LDS_STRIDE];
 const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;
 const int e=d&65535,jt=d>>16,r0=bounds[e]+jt*128,cnt=bounds[e+1]-r0,m0=blockIdx.x*128;
 const size_t row_bytes=mmb_row_bytes<32+GGML_TYPE_IQ2_XXS>(K);
 wave64_tile_gemm_glu<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true,true>(Wg+size_t(e)*expert_bytes+size_t(m0)*row_bytes,Wu+size_t(e)*expert_bytes+size_t(m0)*row_bytes,row_bytes,M-m0,Xh,K,[&](int i){return i<cnt?src[r0+i]:-1;},D,Dh,store_f32,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,Ag,Au,Bs,limit);
}
} // anonymous namespace
extern "C" const void * ds41_compact_gu64_function(){return (const void*)compact_gu64;}
extern "C" hipError_t ds41_compact_gu64_launch(const uint8_t *g,const uint8_t *u,size_t eb,const uint16_t*x,float*d,uint16_t*h,bool f,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,int tiles,float limit){
 compact_gu64<<<dim3((M+127)/128,tiles),512>>>(g,u,eb,x,d,h,f,src,dst,bounds,desc,M,K,limit);return hipGetLastError();
}
#endif
'''
source=out/'compact-gu-wave64.cu';source.write_text(prefix+store+helper+kernel)
cmd=shlex.split(entry['command']);cmd[cmd.index(str(original))]=str(source);cmd[cmd.index('-o')+1]=str(out/'compact-gu-wave64.o');cmd+=['-I'+str(original.parent),'-mwavefrontsize64']
plan={'compile':cmd,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'original_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),'scope':'canonical IQ2 GU same BM128 BN128 WTM32 WTN64, private 512thread wave64, compile only','GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if a.compile:
 with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with (out/'build.log').open('w') as log:
   result=subprocess.run(cmd,cwd=entry['directory'],stdout=log,stderr=subprocess.STDOUT,timeout=180)
  (out/'result.json').write_text(json.dumps({'returncode':result.returncode,'GPU_executed':False})+'\n')
  raise SystemExit(result.returncode)
print(source)
