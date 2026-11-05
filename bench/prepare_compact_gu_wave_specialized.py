#!/usr/bin/env python3
"""Generate/build only by default. No GPU launched by this generator."""
import argparse,json,pathlib,shlex,hashlib,subprocess
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--build-now',action='store_true');p.add_argument('--producer-prefetch',action='store_true');p.add_argument('--activation-prefetch',action='store_true');p.add_argument('--bounded-activation-offsets',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
x=next(x for x in json.load(open(a.build/'compile_commands.json')) if x['file'].endswith('/mmb.cu'));a.activation_prefetch=a.activation_prefetch or a.bounded_activation_offsets;original=pathlib.Path(x['file']);text=original.read_text();start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=text.index('\ntemplate <',start+10);ref=text[start:end].replace('void mmb_tile_gemm_glu(', 'void reference_tile_gemm_glu(',1);ep=ref.index('    float * stg =')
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
if a.producer_prefetch or a.activation_prefetch:
 extra=(root/'bench/compact_gu_producer_prefetch.inc').read_text()
 if a.activation_prefetch:
  extra=extra.replace('fill_bank_prefetched(', 'fill_bank_activation_prefetched(').replace('const uint16_t *x,const int *ids,int K,','const uint16_t *x,const int *ids,int br0,int br1,int br2,int br3,int K,')
  extra=extra.replace('if(arows<=0)', 'if(arows<=0 || ncols<=0)')
  begin=extra.index('#pragma unroll\n for(int i=0;i<4;++i)')
  extra=extra[:begin]+(root/('bench/compact_gu_activation_u32.inc' if a.bounded_activation_offsets else 'bench/compact_gu_activation_prefetch.inc')).read_text()+'\n}\n}\n'
  if a.bounded_activation_offsets:extra=extra.replace('int br0,int br1,int br2,int br3','uint32_t br0,uint32_t br1,uint32_t br2,uint32_t br3')
 pos=probe.index('extern \"C\"')
 probe=probe[:pos]+extra+'\n'+probe[pos:].replace('fill_bank(', 'fill_bank_prefetched(')
 if a.activation_prefetch:
  probe=probe.replace('fill_bank_prefetched(', 'fill_bank_activation_prefetched(')
  # Only callsites, not declaration; each block's ids pointer already offset.
  probe=probe.replace('fill_bank_activation_prefetched(g,u,x,ids,K,','fill_bank_activation_prefetched(g,u,x,ids,br0,br1,br2,br3,K,')
  anchor=' const bool producer=tid<PNT;'
  hoist='''
 int br0=-1,br1=-1,br2=-1,br3=-1;
 if(producer){const int row=tid/4;
  br0=row<ncols?ids[row]:-1;
  br1=row+32<ncols?ids[row+32]:-1;
  br2=row+64<ncols?ids[row+64]:-1;
  br3=row+96<ncols?ids[row+96]:-1;
 }
'''
  if a.bounded_activation_offsets:
   hoist=hoist.replace('int br0=-1,br1=-1,br2=-1,br3=-1;','uint32_t br0=UINT32_MAX,br1=UINT32_MAX,br2=UINT32_MAX,br3=UINT32_MAX;')
   for i in range(4):
    row='row' if i==0 else f'row+{i*32}'
    old=f'br{i}={row}<ncols?ids[{row}]:-1;'
    new=f'{{const int src={row}<ncols?ids[{row}]:-1;br{i}=src>=0?uint32_t(src)*uint32_t(5120*2):UINT32_MAX;}}'
    assert old in hoist;hoist=hoist.replace(old,new)
  probe=probe.replace(anchor,anchor+hoist)

source=out/'control.cu';source.write_text(text+'\n'+ref+'\n'+probe+'\n#include "'+str(root/'bench/compact_gu_wave_specialized_host.inc')+'"\n')
cmd=shlex.split(x['command']);cmd[cmd.index('-o')+1]=str(out/'control.o');cmd[cmd.index('-c')+1]=str(source);cmd+=['-I'+str(original.parent)]
lib=a.build/'runtime/deps/llama.cpp/ggml/src';link=[cmd[0],'--offload-arch=gfx1151',str(out/'control.o'),'-L'+str(lib/'ggml-hip'),'-l:libggml-hip.so.0','-L'+str(lib),'-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(lib/'ggml-hip')+':'+str(lib)+':/opt/rocm/lib','-o',str(out/'control')]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'original_mmb_sha256':hashlib.sha256(text.encode()).hexdigest(),'scope':'rawF32GU botharms;256independentquantweighttiles; source/build only, noGPU'},indent=2)+'\n')
if a.build_now:
 with (out/'compile.log').open('w') as f:subprocess.run(cmd,cwd=x['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
print(out/'plan.json')
