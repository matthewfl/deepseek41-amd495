#!/usr/bin/env python3
"""ONE private compile-only canonical GU immutable selector-codebook control."""
import argparse,pathlib,json,re,hashlib,fcntl,shlex,shutil,subprocess,os
ap=argparse.ArgumentParser();ap.add_argument('--compile',action='store_true');a=ap.parse_args();repo=pathlib.Path(__file__).resolve().parents[1];main=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');build=main/'build/server';out=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-codebook-gu-v1';out.mkdir(exist_ok=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();original=repo/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';text=original.read_text();common=repo/'runtime/deps/llama.cpp/ggml/src/ggml-common.h';header=common.read_text()
def table(name,n):
 b=re.search(r'GGML_TABLE_BEGIN\([^\n]*, '+name+r', \d+\)(.*?)GGML_TABLE_END',header,re.S)[1];v=[int(x,0) for x in re.findall(r'0x[0-9a-fA-F]+|\b\d+\b',b)];assert len(v)==n;return v
grids=table('iq2xxs_grid',256);signs=table('ksigns_iq2xs',128);selectors=[];masks=[]
for grid in grids:
 q=[]
 for pair in range(4):
  lo=((grid>>(16*pair))&255)>>4;hi=((grid>>(16*pair+8))&255)>>4;assert lo in [0,1,2] and hi in [0,1,2];lo*=2;hi*=2;q.append(lo|((lo+1)<<8)|(hi<<16)|((hi+1)<<24))
 selectors.append(q)
for sign in signs:masks.append([(((sign>>(2*p))&1)<<15)|(((sign>>(2*p+1))&1)<<31) for p in range(4)])
def literal(name,rows):return 'static const __device__ __align__(16) uint4 '+name+'['+str(len(rows))+'] = {\n'+',\n'.join(' {'+', '.join('0x%08xu'%x for x in row)+'}' for row in rows)+'\n};\n'
codebook=literal('iq2_selector_grid',selectors)+literal('iq2_selector_sign',masks);(out/'selector-codebooks.inc').write_text(codebook)
start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=text.index('\ntemplate <',start+10);helper=text[start:end].replace('void mmb_tile_gemm_glu(', 'void selector_codebook_tile_gemm_glu(',1)
begin=helper.index('                    auto decode=[&](uint2 q,half scale,uint16_t *dst) {');finish=helper.index('                    decode(iq2_g[i],iq2_gd[i],Ag);',begin)
new='''                    auto decode=[&](uint2 q,half scale,uint16_t *dst) {
                        const uint4 selectors=iq2_selector_grid[(q.x>>(8*il))&255];
                        const uint4 signs=iq2_selector_sign[(q.y>>(7*il))&127];
                        const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
                        const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16);
                        const uint32_t hi=uint32_t(q4x_f2bf(d*43.f));
                        uint4 packet;
                        packet.x=__builtin_amdgcn_perm(hi,lo,selectors.x)^signs.x;
                        packet.y=__builtin_amdgcn_perm(hi,lo,selectors.y)^signs.y;
                        packet.z=__builtin_amdgcn_perm(hi,lo,selectors.z)^signs.z;
                        packet.w=__builtin_amdgcn_perm(hi,lo,selectors.w)^signs.w;
                        *reinterpret_cast<uint4*>(dst+row*MMB_LDS_STRIDE+(tid&1)*32+il*8)=packet;
                    };
''';helper=helper[:begin]+new+helper[finish:];assert helper.count('__builtin_amdgcn_perm')==4
# Same independently expanded BF16 operand oracle used by existing canonical controls.
old='        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'
replacement='''        } else if constexpr(WTYPE==2){
            for(int i=threadIdx.x;i<BM*8;i+=blockDim.x){
                const int row=i/8,col=(i%8)*8;const size_t off=size_t(row)*K+size_t(weight_ks)*64+col;
                *(uint4*)(Ag+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wg+off*2):make_uint4(0,0,0,0);
                *(uint4*)(Au+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wu+off*2):make_uint4(0,0,0,0);
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {''';assert text.count(old)==1;text=text.replace(old,replacement);text=text[:text.index('// F32 x F32 -> F32 GEMM on WMMA:')]+'\n} // namespace\n#endif\n'
wrapper='''
__global__ void __launch_bounds__(256,1) selector_codebook_gu(
 const uint8_t*g,const uint8_t*u,size_t expert_bytes,const uint16_t*x,float*out,uint16_t*hidden,bool store_f32,
 const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit){
 __shared__ __align__(16) uint16_t ag[128*MMB_LDS_STRIDE],au[128*MMB_LDS_STRIDE],bs[128*MMB_LDS_STRIDE];
 const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;
 const int e=d&65535,j=d>>16,r0=bounds[e]+j*128,cnt=bounds[e+1]-r0,m0=blockIdx.x*128;
 constexpr int WT=32+GGML_TYPE_IQ2_XXS;const size_t rowbytes=mmb_row_bytes<WT>(K);
 selector_codebook_tile_gemm_glu<128,128,32,64,WT,true,true>(g+size_t(e)*expert_bytes+size_t(m0)*rowbytes,u+size_t(e)*expert_bytes+size_t(m0)*rowbytes,rowbytes,M-m0,x,K,
  [&](int i){return i<cnt?src[r0+i]:-1;},out,hidden,store_f32,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,ag,au,bs,limit);
}
const void *ds41_selector_codebook_function(){return (const void*)selector_codebook_gu;}
hipError_t ds41_selector_codebook_launch(const uint8_t*g,const uint8_t*u,size_t eb,const uint16_t*x,float*out,uint16_t*hidden,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,int descriptors,float limit){
 selector_codebook_gu<<<dim3((M+127)/128,descriptors),256>>>(g,u,eb,x,out,hidden,sf,src,dst,bounds,desc,M,K,limit);return hipGetLastError();
}
'''
fixture=pathlib.Path.home()/'.cache/ds41-runs/compact-gu-wave64-v1/fixture.inc';h=fixture.read_text();h=h[h.index('// Appended to'):];b=h.index('template<int MODE>');e=h.index('int main(',b);h=h[:b]+h[e:];h=h.replace('ds41_compact_gu64_','ds41_selector_codebook_').replace('arm?512:256','256').replace('w32_vs_w64','canonical_vs_selector_codebook');assert 'repeat_weights' not in h;(out/'fixture.inc').write_text(h)
source=out/'selector-gu.cu';source.write_text(text+'\n#include "'+str(out/'selector-codebooks.inc')+'"\n'+helper+'\n'+wrapper+'\n#include "'+str(out/'fixture.inc')+'"\n');entry=next(v for v in json.loads((build/'compile_commands.json').read_text()) if v['file'].endswith('/mmb.cu'));cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'selector-gu.o');cmd[cmd.index(entry['file'])]=str(source);cmd+=['-I'+str(original.parent),'-save-temps=obj'];assert '-DDS41_MMB_IQ2_PREFETCH' in cmd and '-DDS41_MMB_PAIRED_SHORT_A' in cmd
link=[cmd[0],'--offload-arch=gfx1151',str(out/'selector-gu.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'fixture')];plan={'compile':cmd,'link':link,'source_sha256':sha(source),'original_sha256':sha(original),'common_header_sha256':sha(common),'codebooks_sha256':sha(out/'selector-codebooks.inc'),'fixture_origin_sha256':sha(fixture),'fixture_sha256':sha(out/'fixture.inc'),'CPU_codebook_proof_source':str(main/'bench/check_iq2_selector_codebooks.py'),'CPU_codebook_proof_source_sha256':sha(main/'bench/check_iq2_selector_codebooks.py'),'codebook_bytes':6144,'per_thread_K64':{'eight_weight_packets':8,'magnitude_BF16_rounds':24,'permutes':32,'packed_sign_XOR':32,'aligned_uint4_LDS_stores':8,'new_codebook_requested_bytes':256,'old_codebook_requested_bytes':72},'invariants':'originalIQ2payload/prefetch/scaleassociation/softwareRNE/Bdelivery/barriers/ascendingK16WMMA/epilogue; BM128BN128WTM32WTN64NT256; noleaders/shuffles/ownerrepack; nonperiodicweights andvaryingX inqualified8expert q128/q341 fixture','GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if not a.compile:print('SOURCE ONLY',out);raise SystemExit(0)
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for src in ['runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0','runtime/deps/llama.cpp/ggml/src/libggml-base.so.0']:p=build/src;shutil.copyfile(p.resolve(),out/p.name)
 with (out/'build.log').open('w') as f:
  subprocess.run(cmd,cwd=out,stdout=f,stderr=subprocess.STDOUT,timeout=300,check=True,env=dict(os.environ,CMAKE_BUILD_PARALLEL_LEVEL='32',MAX_JOBS='32'));subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,timeout=60,check=True)
print('COMPILE ONLY complete; resource/ISA report required beforeGPU',out)
