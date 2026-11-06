#!/usr/bin/env python3
"""Prepare or compile ONE private original-codebook LDS control. Never runs GPU."""
import argparse,fcntl,hashlib,json,os,pathlib,shlex,shutil,subprocess
p=argparse.ArgumentParser();p.add_argument('--compile',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1];build=pathlib.Path('/home/llm-server/ds41-adaptive-runtime/build/server');fixture=pathlib.Path.home()/'.cache/ds41-runs/compact-gu-wave64-v1/fixture.inc';out=pathlib.Path.home()/'.cache/ds41-runs/compact-gu-lds-codebook-v1';out.mkdir(exist_ok=True)
original=root/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';text=original.read_text();start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=text.index('\ntemplate <',start+10);helper=text[start:end].replace('void mmb_tile_gemm_glu(', 'void lds_codebook_tile_gemm_glu(',1)
helper=helper.replace('const float *native_routing = nullptr) {','const float *native_routing = nullptr, const uint64_t *lds_grid = nullptr, const uint8_t *lds_sign = nullptr) {',1)
old='const uint8_t *grid=(const uint8_t *)(iq2xxs_grid+((q.x>>(8*il))&255));';assert helper.count(old)==1;helper=helper.replace(old,old.replace('iq2xxs_grid','lds_grid'))
old='const uint8_t signs=ksigns_iq2xs[(q.y>>(7*il))&127];';assert helper.count(old)==1;helper=helper.replace(old,old.replace('ksigns_iq2xs','lds_sign'))
# Baseline expanded-BF16 reference loader only; canonical IQ2 is untouched.
old='        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'
new='''        } else if constexpr(WTYPE==2){
            for(int i=threadIdx.x;i<BM*8;i+=blockDim.x){
                const int row=i/8,col=(i%8)*8;const size_t off=size_t(row)*K+size_t(weight_ks)*64+col;
                *(uint4*)(Ag+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wg+off*2):make_uint4(0,0,0,0);
                *(uint4*)(Au+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wu+off*2):make_uint4(0,0,0,0);
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'''
assert text.count(old)==1;text=text.replace(old,new);text=text[:text.index('// F32 x F32 -> F32 GEMM on WMMA:')]+'\n} // namespace\n#endif\n'
wrapper='''
__global__ void __launch_bounds__(256,1) lds_codebook_gu(
 const uint8_t*g,const uint8_t*u,size_t expert_bytes,const uint16_t*x,float*out,uint16_t*hidden,bool store_f32,
 const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit){
 __shared__ __align__(16) uint16_t ag[128*MMB_LDS_STRIDE],au[128*MMB_LDS_STRIDE],bs[128*MMB_LDS_STRIDE];
 __shared__ __align__(16) uint64_t grid[256];
 __shared__ __align__(16) uint8_t sign[128];
 const int tid=threadIdx.x;
 grid[tid]=iq2xxs_grid[tid];
 if(tid<128)sign[tid]=ksigns_iq2xs[tid];
 __syncthreads();
 const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;
 const int e=d&65535,j=d>>16,r0=bounds[e]+j*128,cnt=bounds[e+1]-r0,m0=blockIdx.x*128;
 constexpr int WT=32+GGML_TYPE_IQ2_XXS;const size_t rowbytes=mmb_row_bytes<WT>(K);
 lds_codebook_tile_gemm_glu<128,128,32,64,WT,true,true>(g+size_t(e)*expert_bytes+size_t(m0)*rowbytes,u+size_t(e)*expert_bytes+size_t(m0)*rowbytes,rowbytes,M-m0,x,K,
  [&](int i){return i<cnt?src[r0+i]:-1;},out,hidden,store_f32,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,ag,au,bs,limit,nullptr,nullptr,nullptr,grid,sign);
}
const void *ds41_codebook_lds_function(){return (const void*)lds_codebook_gu;}
hipError_t ds41_codebook_lds_launch(const uint8_t*g,const uint8_t*u,size_t eb,const uint16_t*x,float*out,uint16_t*hidden,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,int descriptors,float limit){
 lds_codebook_gu<<<dim3((M+127)/128,descriptors),256>>>(g,u,eb,x,out,hidden,sf,src,dst,bounds,desc,M,K,limit);return hipGetLastError();
}
'''
h=fixture.read_text();h=h[h.index('// Appended to'):];b=h.index('template<int MODE>');e=h.index('int main(',b);h=h[:b]+h[e:];h=h.replace('ds41_compact_gu64_','ds41_codebook_lds_').replace('arm?512:256','256').replace('w32_vs_w64','global_vs_LDS_codebook');(out/'fixture.inc').write_text(h)
source=out/'codebook-lds.cu';source.write_text(text+'\n'+helper+'\n'+wrapper+'\n#include "'+str(out/'fixture.inc')+'"\n')
entry=next(v for v in json.loads((build/'compile_commands.json').read_text()) if v['file'].endswith('/mmb.cu'));cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'codebook-lds.o');cmd[cmd.index(entry['file'])]=str(source);cmd+=['-I'+str(original.parent),'-save-temps=obj'];assert '-DDS41_MMB_IQ2_PREFETCH' in cmd
link=[cmd[0],'--offload-arch=gfx1151',str(out/'codebook-lds.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'fixture')]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();r={'compile':cmd,'link':link,'source_sha256':sha(source),'original_sha256':sha(original),'fixture_origin':str(fixture),'fixture_origin_sha256':sha(fixture),'fixture_sha256':sha(out/'fixture.inc'),'candidate_LDS_nominal':55296+2176,'changes':'Original2048B IQ2 grid+128B signs cooperatively copied once perCTA, one extra barrier; identical codewords/math/rawhalf/prefetch/Korder; candidate W32 only.','GPU_executed':False};(out/'plan.json').write_text(json.dumps(r,indent=2)+'\n')
if not a.compile:print('SOURCE ONLY',source);raise SystemExit(0)
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for src in ['runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0','runtime/deps/llama.cpp/ggml/src/libggml-base.so.0']:p=build/src;shutil.copyfile(p.resolve(),out/p.name)
 with (out/'build.log').open('w') as f:
  subprocess.run(cmd,cwd=out,stdout=f,stderr=subprocess.STDOUT,timeout=300,check=True,env=dict(os.environ,CMAKE_BUILD_PARALLEL_LEVEL='32',MAX_JOBS='32'));subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,timeout=60,check=True)
print('COMPILE ONLY complete; root must review resource/ISA gate before GPU')
