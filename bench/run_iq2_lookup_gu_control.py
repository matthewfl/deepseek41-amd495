#!/usr/bin/env python3
"""Prepare private codec-removal GU source; --run requires an idle locked window."""
import argparse,fcntl,json,os,shlex,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--run',action='store_true');p.add_argument('--execute',action='store_true');a=p.parse_args();root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);build=a.build.resolve()
entries=json.loads((build/'compile_commands.json').read_text());entry=next(x for x in entries if x['file'].endswith('/mmb.cu'));original=Path(entry['file']);text=original.read_text()
text=text.replace('WTYPE == 32 + GGML_TYPE_IQ2_XXS','(WTYPE == 32 + GGML_TYPE_IQ2_XXS || WTYPE == 148)')
header=(original.parent/'mmb-quant.cuh').read_text().replace('if constexpr (WTYPE == 0) return','if constexpr (WTYPE == 148) return (size_t)(k / 256) * 66;\n    else if constexpr (WTYPE == 0) return');(out/'mmb-quant-lookup.cuh').write_text(header);text=text.replace('#include \"mmb-quant.cuh\"','#include \"'+str(out/'mmb-quant-lookup.cuh')+'\"')
old="""    uint2 iq2_g[IQ2_ROWS], iq2_u[IQ2_ROWS]; half iq2_gd[IQ2_ROWS], iq2_ud[IQ2_ROWS];"""
new=old+"""
    uint2 lookup_g[IQ2_ROWS],lookup_u[IQ2_ROWS];
    half lookup_gd[IQ2_ROWS],lookup_ud[IQ2_ROWS];

"""
assert text.count(old)==1;text=text.replace(old,new)
old="""                } else {iq2_g[i]=iq2_u[i]=make_uint2(0,0);iq2_gd[i]=iq2_ud[i]=half(0);}
"""
new=old+"""                if constexpr(WTYPE==148){
                const int il=(tid&7)>>1;
                auto lookup=[&](uint2 q,half scale,uint2 &grid,half &d){
                    grid=*reinterpret_cast<const uint2*>(iq2xxs_grid+((q.x>>(8*il))&255));
                    const uint8_t signs=ksigns_iq2xs[(q.y>>(7*il))&127];
                    for(int j=0;j<8;j++){unsigned mask=unsigned((signs>>j)&1)<<(8*(j&3)+7);if(j<4)grid.x|=mask;else grid.y|=mask;}
                    for(int j=0;j<4;j++)grid.x|=((q.y>>(28+j))&1u)<<(8*j+6);
                    d=scale;
                };
                lookup(iq2_g[i],iq2_gd[i],lookup_g[i],lookup_gd[i]);
                lookup(iq2_u[i],iq2_ud[i],lookup_u[i],lookup_ud[i]);
                }
"""
assert text.count(old)==1;text=text.replace(old,new)
begin=text.index('                    auto decode=[&](uint2 q,half scale,uint16_t *dst) {');end=text.index('                }\n            }',begin)
original_decode=text[begin:end]
text=text[:begin]+"""                    if constexpr(WTYPE==148){
                    auto decode=[&](uint2 grid,half scale,uint16_t *dst) {
                        unsigned nibble=0;for(int j=0;j<4;j++)nibble|=((grid.x>>(8*j+6))&1u)<<j;
                        const float d=float(scale)*(0.5f+nibble)*0.25f;
#pragma unroll
                        for(int j=0;j<8;++j){const unsigned word=j<4?grid.x:grid.y;
                            const unsigned code=(word>>(8*(j&3)))&255,magnitude=code&63;
                            dst[row*MMB_LDS_STRIDE+(tid&1)*32+il*8+j]=q4x_f2bf(d*magnitude*(code&128?-1.f:1.f));}
                    };
                    decode(lookup_g[i],lookup_gd[i],Ag);
                    decode(lookup_u[i],lookup_ud[i],Au);
"""+'                    } else {\n'+original_decode+'                    }\n'+text[end:]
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
