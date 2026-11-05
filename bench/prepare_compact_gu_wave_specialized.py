#!/usr/bin/env python3
"""Generate/build only by default. No GPU launched by this generator."""
import argparse,json,pathlib,shlex,hashlib,subprocess
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--build-now',action='store_true');p.add_argument('--producer-prefetch',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
x=next(x for x in json.load(open(a.build/'compile_commands.json')) if x['file'].endswith('/mmb.cu'));original=pathlib.Path(x['file']);text=original.read_text();start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=text.index('\ntemplate <',start+10);ref=text[start:end].replace('void mmb_tile_gemm_glu(', 'void reference_tile_gemm_glu(',1);ep=ref.index('    float * stg =')
ref=ref[:ep]+'''    // Same raw F32 gate/up observable contract in BOTH arms.
#pragma unroll
    for(int i=0;i<TM;++i)
#pragma unroll
     for(int j=0;j<TN;++j)
#pragma unroll
      for(int e=0;e<8;++e){
       const int row=wm*WTM+i*16+(lane&15),col=wn*WTN+j*16+2*e+(lane>>4);
       if(row<a_rows&&col<n_cols){D[size_t(col)*M+row]=accg[i][j][e];reinterpret_cast<float*>(Dh)[size_t(col)*M+row]=accu[i][j][e];}
      }
}\n'''
probe=(root/'bench/compact_gu_wave_specialized_probe.cu').read_text();probe='\n'.join(l for l in probe.splitlines() if not l.startswith('#include'))
needle=' constexpr int K=5120;';probe=probe.replace(needle,needle+'''\n const size_t expert_bytes=size_t(arows)*(K/256)*sizeof(block_iq2_xxs),expert=blockIdx.x;
 g+=expert*expert_bytes;u+=expert*expert_bytes;ids+=expert*ncols;out_g+=expert*128*arows;out_u+=expert*128*arows;''',1).replace('out_g[size_t(col)*BM+row]','out_g[size_t(col)*arows+row]').replace('out_u[size_t(col)*BM+row]','out_u[size_t(col)*arows+row]')
if a.producer_prefetch:
 extra=(root/'bench/compact_gu_producer_prefetch.inc').read_text()
 pos=probe.index('extern \"C\"')
 probe=probe[:pos]+extra+'\n'+probe[pos:].replace('fill_bank(', 'fill_bank_prefetched(')
source=out/'control.cu';source.write_text(text+'\n'+ref+'\n'+probe+'\n#include "'+str(root/'bench/compact_gu_wave_specialized_host.inc')+'"\n')
cmd=shlex.split(x['command']);cmd[cmd.index('-o')+1]=str(out/'control.o');cmd[cmd.index('-c')+1]=str(source);cmd+=['-I'+str(original.parent)]
lib=a.build/'runtime/deps/llama.cpp/ggml/src';link=[cmd[0],'--offload-arch=gfx1151',str(out/'control.o'),'-L'+str(lib/'ggml-hip'),'-l:libggml-hip.so.0','-L'+str(lib),'-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(lib/'ggml-hip')+':'+str(lib)+':/opt/rocm/lib','-o',str(out/'control')]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'original_mmb_sha256':hashlib.sha256(text.encode()).hexdigest(),'scope':'rawF32GU botharms;256independentquantweighttiles; source/build only, noGPU'},indent=2)+'\n')
if a.build_now:
 with (out/'compile.log').open('w') as f:subprocess.run(cmd,cwd=x['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
print(out/'plan.json')
