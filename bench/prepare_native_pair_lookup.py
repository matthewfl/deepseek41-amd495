#!/usr/bin/env python3
"""Compile-only exact universal native FP4 pair decode, no production edits."""
import argparse,hashlib,json,pathlib,shlex,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--compile',action='store_true');a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];p=a.output.resolve();p.mkdir(exist_ok=False)
original=r/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';native=original.parent/'mmb-ds41-bulk.cuh';s=original.read_text();start=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=s.index('\ntemplate <',start+10);prefix=s[:end]+'\n}\n';bulk=native.read_text();bulk=bulk[:bulk.index('\nbool ggml_cuda_ds41_bulk_ffn_supported')]
launch='''
extern "C" void native_pair_instantiate(int arm,const uint64_t*p,const uint8_t*f,const uint16_t*x,uint16_t*h,float*y,const float*r,const int32_t*src,const int32_t*dst,const int32_t*b,const uint32_t*d,int M,int K,int E,float limit,dim3 grid,hipStream_t stream){
 if(arm==0)ds41_bulk_native_gate_up<128,32,32><<<grid,256,0,stream>>>(p,f,x,h,r,src,dst,b,d,M,K,E,limit);
 if(arm==1)ds41_bulk_native_gate_up<64,16,32><<<grid,256,0,stream>>>(p,f,x,h,r,src,dst,b,d,M,K,E,limit);
 if(arm==2)ds41_bulk_native_project<2,128,32,32><<<grid,256,0,stream>>>(p,f,x,y,src,dst,b,d,M,K,E);
 if(arm==3)ds41_bulk_native_project<2,64,16,32><<<grid,256,0,stream>>>(p,f,x,y,src,dst,b,d,M,K,E);
}
#endif
'''
# Prefix keeps original template bodies; instantiate only four actual native paths.
base=prefix+bulk+launch
anchor='__device__ __forceinline__ uint4 mmb_decode_native_fp4_packet(uint32_t packet, unsigned exponent) {'
x=prefix.index(anchor);y=prefix.index('\n}\n',x)+3
canonical=prefix[x:y].replace('mmb_decode_native_fp4_packet(', 'native_pair_canonical_packet(',1)
extra='''
} // original namespace
struct __align__(16) native_pair_cache_type {uint32_t before[64];uint32_t entries[65536];uint32_t after[64];};
static_assert(sizeof(native_pair_cache_type)==262144+512);
extern "C" {
__device__ native_pair_cache_type native_pair_cache;
__global__ void native_pair_cache_init(){
 const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<64){native_pair_cache.before[i]=0xa7a7a7a7u;native_pair_cache.after[i]=0xa7a7a7a7u;}
 if(i<65536)native_pair_cache.entries[i]=native_pair_canonical_packet((i&255)*0x01010101u,i>>8).x;
}
}
namespace {
__device__ __forceinline__ uint4 mmb_decode_native_fp4_packet(uint32_t packet,unsigned exponent){
 const unsigned base=exponent<<8;
 return make_uint4(native_pair_cache.entries[base|(packet&255)],native_pair_cache.entries[base|((packet>>8)&255)],native_pair_cache.entries[base|((packet>>16)&255)],native_pair_cache.entries[base|(packet>>24)]);
}
'''
candidate=prefix[:x]+canonical+extra+prefix[y:]
# Guarded direct loader used by SMALL/down also has a duplicated canonical body.
x=candidate.index('                const float scale = __uint_as_float',candidate.index('template <int BM>\n__device__ __forceinline__ void mmb_load_native_fp4_tile'))
# Use the exact line's length rather than assuming formatting.
y=candidate.index('\n',candidate.index('                result = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);',x))
candidate=candidate[:x]+'                result = mmb_decode_native_fp4_packet(packet, exponent);'+candidate[y:]
probe='\nextern "C" __global__ void native_pair_decode_probe(uint4*canonical,uint4*lookup){\n const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;\n if(i>=262144)return;\n const unsigned position=i>>16,e=(i>>8)&255,pair=i&255,shift=8*position;\n const uint32_t packet=(0x87654321u&~(255u<<shift))|(pair<<shift);\n canonical[i]=native_pair_canonical_packet(packet,e);\n lookup[i]=mmb_decode_native_fp4_packet(packet,e);\n}\n'
candidate+=bulk+probe+launch
(p/'baseline.cu').write_text(base);(p/'candidate.cu').write_text(candidate)
entry=next(x for x in json.loads((r/'build/server/compile_commands.json').read_text())if x['file'].endswith('/mmb.cu'));commands={}
for role in ['baseline','candidate']:
 cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(p/(role+'.o'));cmd[cmd.index(entry['file'])]=str(p/(role+'.cu'));cmd+=['-I'+str(original.parent),'--save-temps=obj'];commands[role]=cmd
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();plan={'commands':commands,'source_pins':{str(f):sha(f)for f in [original,native,p/'baseline.cu',p/'candidate.cu']},'owner_bytes':262656,'scope':'model-independent all256 E8M0 exponents x256 signed FP4 code pairs; unchanged native raw payload, BF16 weight and activation boundaries, all four native kernels; no IQ2/Q2 change','gates':['Baseline four native kernels match current c382 after only proven relocations/local labels.','No private or spills; report all native VGPR/LDS and encoded allocation; unchanged WMMA arithmetic and output boundaries.','Decoder must remove repeated level multiply/software BF16 round and reduce body instruction count materially, without perexpert expansion.','If compile qualifies, all65536 table entries and allpacket positions must match independent canonical GPU/CPU including zero/subnormal/overflow/NaN handling; whole native FFN output oracles and guards mandatory before timing.','Startup fence/table lifetime and guards must be qualified; no uninitialized table consumers. All lookup cost included; initialization reported separately.','Require >=1.25x complete native operators across BIG/SMALL and representative mixtures before integration; actual model quality/admission/capture checks remain.'],'GPU_execution':False};(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p,flush=True)
if a.compile:
 results=[]
 for role,cmd in commands.items():
  t=time.monotonic()
  with(p/(role+'-compile.log')).open('w')as log:res=subprocess.run(cmd,cwd=p,stdout=log,stderr=subprocess.STDOUT,timeout=90)
  results.append({'role':role,'exit':res.returncode,'seconds':time.monotonic()-t});(p/'compile-result.json').write_text(json.dumps(results,indent=2)+'\n')
  if res.returncode:raise SystemExit(res.returncode)
