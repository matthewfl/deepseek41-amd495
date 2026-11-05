#!/usr/bin/env python3
"""Prepare private same-size quantized SOA GU source; --run requires an idle locked window."""
import argparse,fcntl,json,os,shlex,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--run',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);build=a.build.resolve()
entries=json.loads((build/'compile_commands.json').read_text());entry=next(x for x in entries if x['file'].endswith('/mmb.cu'));original=Path(entry['file']);text=original.read_text()
header=(original.parent/'mmb-quant.cuh').read_text();header=header.replace('if constexpr (WTYPE == 0) return','if constexpr (WTYPE == 148) return 16;\n    else if constexpr (WTYPE == 0) return');(out/'mmb-quant-soa.cuh').write_text(header)
text=text.replace('#include "mmb-quant.cuh"','#include "'+str(out/'mmb-quant-soa.cuh')+'"')
text=text.replace('WTYPE == 32 + GGML_TYPE_IQ2_XXS','(WTYPE == 32 + GGML_TYPE_IQ2_XXS || WTYPE == 148)')
old="""                    const auto *g=(const block_iq2_xxs *)(Wg+(size_t)row*wrow_bytes)+ks/4;"""
new="""                    if constexpr(WTYPE==148){
                        const size_t off=(size_t(ks)*M+row)*16+(tid&1)*8;
                        iq2_g[i]=*reinterpret_cast<const uint2*>(Wg+off);iq2_u[i]=*reinterpret_cast<const uint2*>(Wu+off);
                        const size_t so=size_t(K)*M/4+(size_t(ks/4)*M+row)*2-size_t(m0)*14;
                        iq2_gd[i]=*reinterpret_cast<const half*>(Wg+so);iq2_ud[i]=*reinterpret_cast<const half*>(Wu+so);
                    } else {
"""+old
assert text.count(old)==1;text=text.replace(old,new)
old="""                    iq2_gd[i]=g->d;iq2_ud[i]=u->d;"""
assert text.count(old)==1;text=text.replace(old,old+'\n                    }')
source=out/'gu-control.cu';source.write_text(text+'\n#include "'+str(root/'bench/iq2_soa_gu_control.inc')+'"\n');cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'gu-control.o');cmd[cmd.index(str(original))]=str(source);cmd+=['-I'+str(original.parent)]
link=[cmd[0],'--offload-arch=gfx1151',str(out/'gu-control.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'gu-control')]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'scope':'fixed8 compact hot experts48..55, same8192 roster; standaloneGU only','extra_quantized_copy_bytes':48660480,'production_edits':False},indent=2)+'\n')
if not a.run:print('Prepared only:',source);raise SystemExit(0)
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lib=build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'build.log').open('w') as f:
  subprocess.run(cmd,cwd=entry['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
  subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
 with (out/'gdb.log').open('w') as f:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'gu-control')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180,env=dict(os.environ,LD_LIBRARY_PATH=str(out)+':/opt/rocm/lib'))
