#!/usr/bin/env python3
"""Compile-only model-independent exact IQ2 half/subscale magnitude cache."""
import argparse,hashlib,json,pathlib,shlex,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--compile',action='store_true');a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];p=a.output.resolve();p.mkdir(exist_ok=False)
original=r/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';s=original.read_text();start=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=s.index('\ntemplate <',start+10);helper=s[start:end].replace('void mmb_tile_gemm_glu(', 'void iq2_universal_tile_gemm_glu(',1)
old='''                            const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
                            const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16);
                            const uint32_t hi=uint32_t(q4x_f2bf(d*43.f));'''
new='''                            const uint16_t scale_bits=__builtin_bit_cast(uint16_t,scale);
                            const uint2 magnitude=iq2_magnitude_cache.entries[(uint32_t(scale_bits)<<4)|(q.y>>28)];
                            const uint32_t lo=magnitude.x,hi=magnitude.y;''';assert helper.count(old)==1;helper=helper.replace(old,new)
ws=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4 = false>\n__global__',end)
ws=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4 = false>\n__global__',ws+10);we=s.index('// F32 x F32 -> F32 GEMM',ws)
wrapper=s[ws:we].replace('mmb_iq2_selector_routed_glu_kernel(', 'iq2_universal_routed_glu_kernel(',1).replace('mmb_tile_gemm_glu<','iq2_universal_tile_gemm_glu<');assert 'true, DS4, true>'in wrapper
extra='''
} // original anonymous namespace
struct __align__(16) iq2_universal_cache_type {
 uint32_t before[64];uint2 entries[1u<<20];uint32_t after[64];
};
static_assert(sizeof(iq2_universal_cache_type)==(1u<<23)+512);
extern "C" {
__device__ iq2_universal_cache_type iq2_magnitude_cache;
__global__ void iq2_magnitude_cache_init(){
 const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<64){iq2_magnitude_cache.before[i]=0xa7a7a7a7u;iq2_magnitude_cache.after[i]=0xa7a7a7a7u;}
 if(i>=(1u<<20))return;
 const uint16_t bits=i>>4;const unsigned nibble=i&15;
 const float d=float(__builtin_bit_cast(_Float16,bits))*(0.5f+nibble)*0.25f;
 iq2_magnitude_cache.entries[i]=make_uint2(uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16),uint32_t(q4x_f2bf(d*43.f)));
}
}
namespace {
'''
launch='''
}
extern "C" void iq2_universal_instantiate(const uint8_t*g,const uint8_t*u,const void*const*gp,const void*const*up,size_t bytes,const uint16_t*x,float*d,uint16_t*dh,bool f32,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit,const uint8_t*formats,dim3 grid,hipStream_t stream){
 iq2_universal_routed_glu_kernel<128,128,32,64,48,true><<<grid,256,0,stream>>>(g,u,gp,up,bytes,x,d,dh,f32,src,dst,bounds,desc,M,K,limit,formats);
}
#endif
'''
text=s[:start]+extra+helper+'\n'+wrapper+launch;(p/'candidate.cu').write_text(text);(p/'helper.cuh').write_text(helper)
# Every half/subscale combination maps to one unique 8-byte entry. The final
# entry is bounded, and each packed result is interpreted in the same order.
assert (65535<<4)|15==(1<<20)-1
entry=next(x for x in json.loads((r/'build/server/compile_commands.json').read_text())if x['file'].endswith('/mmb.cu'));cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(p/'candidate.o');cmd[cmd.index(entry['file'])]=str(p/'candidate.cu');cmd+=['-I'+str(original.parent),'--save-temps=obj']
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
plan={'compile':cmd,'cwd':str(p),'pins':{str(f):sha(f)for f in [original,p/'candidate.cu',p/'helper.cuh']},'GPU_execution':False,'owner_bytes':8389120,'representation':'one universal 65536half_bits x16subscale x8byte table, guarded; original66-byte IQ2 payload, selector/sign tables and cachedK256halfscales unchanged','init':'one module-lifetime GPU initialization; fence before consumers, report startup cost separately; no permodel/perexpert/version rebuild','gates':['Same55296LDS, no private/spills, encoded VGPR no greater than baseline264, same64WMMA static core schedule.','Weight region must remove F32 scale/magnitude/BF16-round construction, no new private spills; report lookup load/guard/ALU counts and scheduling.','All finite half/subscale magnitude entries exact to independent original F32 association and BF16 rounding, high padding0, both guards; preserve original poisonedF32/BF16/188743680CPUdecodedword/FP64/immutable gates at q128/q341.','Time complete GU with all lookups, >=1.25x both sizes and positive bothABBArounds before any FFN/integration; no fixed format/geometry sweep.'],'not_claimed':'startup/model admission/global cache residency/sustained TPS'};(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p,flush=True)
if a.compile:
 t=time.monotonic()
 with(p/'compile.log').open('w')as log:res=subprocess.run(cmd,cwd=p,stdout=log,stderr=subprocess.STDOUT,timeout=90)
 (p/'compile-result.json').write_text(json.dumps({'exit':res.returncode,'seconds':time.monotonic()-t,'GPU_execution':False},indent=2)+'\n');raise SystemExit(res.returncode)
