#!/usr/bin/env python3
"""Prepare private codec-removal GU source; --run requires an idle locked window."""
import argparse,fcntl,json,os,shlex,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--run',action='store_true');p.add_argument('--execute',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);build=a.build.resolve()
entries=json.loads((build/'compile_commands.json').read_text());entry=next(x for x in entries if x['file'].endswith('/mmb.cu'));original=Path(entry['file']);text=original.read_text()
header=(original.parent/'mmb-quant.cuh').read_text().replace('if constexpr (WTYPE == 0) return','if constexpr (WTYPE == 148) return (size_t)(k / 256) * 66;\n    else if constexpr (WTYPE == 0) return');(out/'mmb-quant-raw32.cuh').write_text(header);text=text.replace('#include "mmb-quant.cuh"','#include "'+str(out/'mmb-quant-raw32.cuh')+'"')
text=text.replace('WTYPE == 32 + GGML_TYPE_IQ2_XXS','(WTYPE == 32 + GGML_TYPE_IQ2_XXS || WTYPE == 148)')
old='half iq2_gd[IQ2_ROWS], iq2_ud[IQ2_ROWS];';new='using scale_storage=std::conditional_t<WTYPE==148,uint32_t,half>; scale_storage iq2_gd[IQ2_ROWS],iq2_ud[IQ2_ROWS];'
assert text.count(old)==1;text=text.replace(old,new)
old='                    iq2_gd[i]=g->d;iq2_ud[i]=u->d;';new='                    if constexpr(WTYPE==148){local_gscale=uint32_t(*reinterpret_cast<const uint16_t*>(&g->d));local_uscale=uint32_t(*reinterpret_cast<const uint16_t*>(&u->d));}else{iq2_gd[i]=g->d;iq2_ud[i]=u->d;}'
assert text.count(old)==1;text=text.replace(old,new)
old='auto decode=[&](uint2 q,half scale,uint16_t *dst) {';new='auto decode=[&](uint2 q,scale_storage rawscale,uint16_t *dst) {\n                        half scale;\n                        if constexpr(WTYPE==148){asm volatile("" : "+v"(rawscale));scale=__builtin_bit_cast(half,uint16_t(rawscale));}else scale=rawscale;'
assert text.count(old)==1;text=text.replace(old,new)
old='                if(row<BM && row<a_rows) {';new='                uint32_t local_gscale=0,local_uscale=0;\n                if(row<BM && row<a_rows) {'
assert text.count(old)==1;text=text.replace(old,new)
old='                } else {iq2_g[i]=iq2_u[i]=make_uint2(0,0);iq2_gd[i]=iq2_ud[i]=half(0);}';new='                } else {iq2_g[i]=iq2_u[i]=make_uint2(0,0);if constexpr(WTYPE!=148){iq2_gd[i]=iq2_ud[i]=half(0);}}\n                if constexpr(WTYPE==148){iq2_gd[i]=local_gscale;iq2_ud[i]=local_uscale;}'
assert text.count(old)==1;text=text.replace(old,new)
source=out/'gu-control.cu';source.write_text(text+'\n#include "'+str(root/'bench/iq2_lookup_gu_control.inc')+'"\n');cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'gu-control.o');cmd[cmd.index(str(original))]=str(source);cmd+=['-I'+str(original.parent)]
link=[cmd[0],'--offload-arch=gfx1151',str(out/'gu-control.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'gu-control')]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'scope':'fixed8 compact hot experts48..55, same8192 roster; standaloneGU only','expanded_weights':False,'production_edits':False},indent=2)+'\n')
if not a.run:print('Prepared only:',source);raise SystemExit(0)
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lib=build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'build.log').open('w') as f:
  subprocess.run(cmd,cwd=entry['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
  subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
 if not a.execute:print('BUILD_ONLY terminal; resource/ISA review required:',out/'gu-control.o');raise SystemExit(0)
 with (out/'gdb.log').open('w') as f:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'gu-control')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180,env=dict(os.environ,LD_LIBRARY_PATH=str(out)+':/opt/rocm/lib'))
