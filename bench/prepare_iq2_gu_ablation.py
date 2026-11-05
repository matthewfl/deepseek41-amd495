#!/usr/bin/env python3
"""Private GU attribution only; default prepares source without compilation/GPU."""
import argparse,fcntl,hashlib,json,os,shlex,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--run',action='store_true');p.add_argument('--jouter',action='store_true');p.add_argument('--build-only',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);build=a.build.resolve()
entry=next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'));original=Path(entry['file']);text=original.read_text()
# Copy the exact production helper, changing only compile-time attribution modes.
start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,')
end=text.index('\ntemplate <',start+10)
helper=text[start:end].replace('template <int BM,','template <int MODE, int BM,',1).replace('void mmb_tile_gemm_glu(', 'void diagnostic_tile_gemm_glu(',1)
anchor='    load_regs(0); store_lds(); __syncthreads();'
assert helper.count(anchor)==1
# Each decoded BF16 word is forced through a volatile read and stage-visible checksum.
branch='''    if constexpr(MODE==2){
        load_regs(0);store_lds();__syncthreads();
        const int stages=K/MMB_BK;
        for(int ks=0;ks<stages;++ks){
            if(ks+1<stages)load_regs(ks+1);
            unsigned long long sum=0;
            for(int q=tid;q<3*BM*MMB_BK;q+=MMB_NT){
                const int matrix=q/(BM*MMB_BK),v=q%(BM*MMB_BK);
                volatile uint16_t *tile=matrix==0?Ag:matrix==1?Au:Bs;
                sum+=(unsigned long long)tile[(v/MMB_BK)*MMB_LDS_STRIDE+v%MMB_BK]*(q+1);
            }
            const size_t tile=size_t(blockIdx.y)*gridDim.x+blockIdx.x;
            reinterpret_cast<unsigned long long*>(D)[(tile*stages+ks)*MMB_NT+tid]=sum;
            __syncthreads();if(ks+1<stages)store_lds();__syncthreads();
        }
        return;
    }
'''
helper=helper.replace(anchor,branch+anchor)
# PRELOADED keeps identical K-loop, WMMA operands/accumulators and barriers,
# but repeatedly consumes first-stage LDS. No later weights/activation delivery.
helper=helper.replace('if (ks + 1 < nks) load_regs(ks + 1);','if constexpr(MODE!=1){if (ks + 1 < nks) load_regs(ks + 1);}')
helper=helper.replace('if (ks + 1 < nks) store_lds();','if constexpr(MODE!=1){if (ks + 1 < nks) store_lds();}')
# ONE optional j-outer/ping-pong-B schedule, unchanged accumulators/math.
jhelper=''
if a.jouter:
 jbody='''
            if constexpr(DS4 && BM==128){
                static_assert(TM==2 && TN==4,"scoped WTM32/WTN64 schedule");
                const int r=lane&15;v16s ag[TM],au[TM];
#pragma unroll
                for(int i=0;i<TM;++i){const int off=(wm*WTM+i*16+r)*MMB_LDS_STRIDE+kk;
                    ag[i]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                    au[i]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});}
                auto load_b=[&](const int j){v16s b={};if(!TAIL || jact[j]){const uint16_t*p=Bs+(wn*WTN+j*16+r)*MMB_LDS_STRIDE+kk;
                    b=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}return b;};
                auto mma_j=[&](const int j,const v16s &b){if(!TAIL || jact[j]){
#pragma unroll
                    for(int i=0;i<TM;++i){
                        accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b,ag[i],accg[i][j]);
                        accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b,au[i],accu[i][j]);}}};
                v16s b0=load_b(0),b1=load_b(1);
                mma_j(0,b0);b0=load_b(2);
                mma_j(1,b1);b1=load_b(3);
                mma_j(2,b0);mma_j(3,b1);
            } else
'''
 jhelper=helper.replace('diagnostic_tile_gemm_glu','jouter_tile_gemm_glu')
 begin='#if defined(DS41_MMB_PAIRED_SHORT_A)'
 pos=0;changed=0
 while True:
  start=jhelper.find(begin,pos)
  if start<0:break
  finish=jhelper.index('#endif',start)+len('#endif')
  jhelper=jhelper[:start]+jbody+jhelper[finish:];pos=start+len(jbody);changed+=1
 assert changed==2

# Existing independent BF16 control loader, used ONLY for baseline correctness.
old='        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'
new='''        } else if constexpr(WTYPE==2){
            for(int i=threadIdx.x;i<BM*8;i+=blockDim.x){
                const int row=i/8,col=(i%8)*8;const size_t off=size_t(row)*K+size_t(weight_ks)*64+col;
                *(uint4*)(Ag+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wg+off*2):make_uint4(0,0,0,0);
                *(uint4*)(Au+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wu+off*2):make_uint4(0,0,0,0);
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'''
assert text.count(old)==1;text=text.replace(old,new)
source=out/'gu-ablation.cu';source.write_text(text+'\n'+helper+'\n'+jhelper+'\n#include "'+str(root/('bench/iq2_gu_jouter.inc' if a.jouter else 'bench/iq2_gu_ablation.inc'))+'"\n')
cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'gu-ablation.o');cmd[cmd.index(str(original))]=str(source);cmd+=['-I'+str(original.parent)]
link=[cmd[0],'--offload-arch=gfx1151',str(out/'gu-ablation.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'gu-ablation')]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'original_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),'scope':'full vs preloaded WMMA vs decoded delivery; runtimes not subtractable','production_edits':False},indent=2)+'\n')
if not a.run:print('SOURCE PREP ONLY',source);raise SystemExit(0)
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lib=build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'build.log').open('w') as f:
  subprocess.run(cmd,cwd=entry['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
  subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
 if a.build_only:print('BUILD ONLY terminal; ISA/resource gate required before GPU');raise SystemExit(0)
 with (out/'gdb.log').open('w') as f:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'gu-ablation')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180,env=dict(os.environ,LD_LIBRARY_PATH=str(out)+':/opt/rocm/lib'))
