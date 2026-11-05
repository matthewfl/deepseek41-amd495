#!/usr/bin/env python3
"""ONE BM64/BN256 packed-route-input GU control; default source preparation."""
import argparse,fcntl,hashlib,json,os,shlex,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--run',action='store_true');p.add_argument('--build-only',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);build=a.build.resolve()
entry=next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'));original=Path(entry['file']);text=original.read_text()
start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=text.index('\ntemplate <',start+10);helper=text[start:end].replace('void mmb_tile_gemm_glu(','void packed_tile_gemm_glu(',1)
# Preserve the EXACT short-A48operandwords and dynamic K16 loop policy forBM64.
assert helper.count('DS4 && BM==128')==3
helper=helper.replace('DS4 && BM==128','DS4 && (BM==128 || BM==64)')
old='    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; brow[i] = xrow(c >> 3); }';assert helper.count(old)==1;helper=helper.replace('#pragma unroll\n'+old,'    // Packed tile input has explicit contiguous/padded rows; no brow lifetime.')
old='bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);';assert helper.count(old)==1
helper=helper.replace(old,'bst[i] = *(const uint4 *)(Xh + size_t(c >> 3) * K + ks * MMB_BK + off);')
# Avoid compiler private-memory lowering of the eight-packet prefetch array.
assert helper.count('    uint4 bst[B_ITEMS];')==1
helper=helper.replace('    uint4 bst[B_ITEMS];','    static_assert(B_ITEMS==8,"one scoped BN256 control");\n    uint4 '+','.join('bst'+str(i) for i in range(8))+';')
load_start=helper.index('#pragma unroll\n        for (int i = 0; i < B_ITEMS; ++i) {')
load_end=helper.index('\n        }',load_start)+len('\n        }')
helper=helper[:load_start]+'\n'.join('        {const int c=tid+'+str(i)+'*MMB_NT,off=(c&7)*8;bst'+str(i)+'=*(const uint4*)(Xh+size_t(c>>3)*K+ks*MMB_BK+off);}' for i in range(8))+helper[load_end:]
old_store='#pragma unroll\n        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }'
assert helper.count(old_store)==1
helper=helper.replace(old_store,'        auto *packet_base=Bs+(tid>>3)*MMB_LDS_STRIDE+(tid&7)*8;\n'+'\n'.join('        *(uint4*)(packet_base+'+str(i)+'*32*MMB_LDS_STRIDE)=bst'+str(i)+';' for i in range(8)))

# Independent expanded-BF16 baseline control loader, no change to IQ2 path.
old='        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'
new='''        } else if constexpr(WTYPE==2){
            for(int i=threadIdx.x;i<BM*8;i+=blockDim.x){const int row=i/8,col=(i%8)*8;const size_t off=size_t(row)*K+size_t(weight_ks)*64+col;
                *(uint4*)(Ag+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wg+off*2):make_uint4(0,0,0,0);
                *(uint4*)(Au+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wu+off*2):make_uint4(0,0,0,0);}
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'''
assert text.count(old)==1;text=text.replace(old,new)
source=out/'wide-gu.cu';source.write_text(text+'\n'+helper+'\n#include "'+str(root/'bench/iq2_wide_gu_control.inc')+'"\n')
cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'wide-gu.o');cmd[cmd.index(str(original))]=str(source);cmd+=['-I'+str(original.parent)]
link=[cmd[0],'--offload-arch=gfx1151',str(out/'wide-gu.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'wide-gu')]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'original_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),'generated_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'harness_sha256':hashlib.sha256((root/'bench/iq2_wide_gu_control.inc').read_bytes()).hexdigest(),'scope':'ONEBM64BN256/WTM32WTN64,packedBF16routeinput,actual16K/32Kuniformrosters','production_edits':False},indent=2)+'\n')
if not a.run:print('SOURCE PREP ONLY',source);raise SystemExit(0)
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);lib=build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'build.log').open('w') as f:subprocess.run(cmd,cwd=entry['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
 if a.build_only:print('BUILD ONLY; resource/ISA gate before GPU');raise SystemExit(0)
 with (out/'gdb.log').open('w') as f:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'wide-gu')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180,env=dict(os.environ,LD_LIBRARY_PATH=str(out)+':/opt/rocm/lib'))
