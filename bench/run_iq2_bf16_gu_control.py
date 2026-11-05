#!/usr/bin/env python3
"""Prepare private codec-removal GU source; --run requires an idle locked window."""
import argparse,fcntl,json,os,shlex,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--run',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);build=a.build.resolve()
entries=json.loads((build/'compile_commands.json').read_text());entry=next(x for x in entries if x['file'].endswith('/mmb.cu'));original=Path(entry['file']);text=original.read_text()
old='''        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'''
new='''        } else if constexpr (WTYPE == 2) {
            // Diagnostic only: same BF16 row bytes as existing single-projection loader.
            for(int i=threadIdx.x;i<BM*8;i+=blockDim.x){
                const int row=i/8,col=(i%8)*8;
                const size_t offset=size_t(row)*K+size_t(weight_ks)*64+col;
                *(uint4*)(Ag+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wg+offset*2):make_uint4(0,0,0,0);
                *(uint4*)(Au+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wu+offset*2):make_uint4(0,0,0,0);
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'''
assert text.count(old)==1;text=text.replace(old,new)
source=out/'gu-control.cu';source.write_text(text+'\n#include "'+str(root/'bench/iq2_bf16_gu_control.inc')+'"\n');cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'gu-control.o');cmd[cmd.index(str(original))]=str(source);cmd+=['-I'+str(original.parent)]
link=[cmd[0],'--offload-arch=gfx1151',str(out/'gu-control.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'gu-control')]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'scope':'fixed8 compact hot experts48..55, same8192 roster; standaloneGU only','expanded_bytes':377487360,'production_edits':False},indent=2)+'\n')
if not a.run:print('Prepared only:',source);raise SystemExit(0)
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lib=build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'build.log').open('w') as f:
  subprocess.run(cmd,cwd=entry['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
  subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
 with (out/'gdb.log').open('w') as f:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'gu-control')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180,env=dict(os.environ,LD_LIBRARY_PATH=str(out)+':/opt/rocm/lib'))
