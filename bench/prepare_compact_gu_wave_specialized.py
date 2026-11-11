#!/usr/bin/env python3
"""Generate/build only by default. No GPU launched by this generator."""
import argparse,json,pathlib,shlex,hashlib,subprocess
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--build-now',action='store_true');p.add_argument('--producer-prefetch',action='store_true');p.add_argument('--activation-prefetch',action='store_true');p.add_argument('--bounded-activation-offsets',action='store_true');p.add_argument('--split-consumer-roles',action='store_true');p.add_argument('--selector-producer',action='store_true');a=p.parse_args();
if a.selector_producer and (not a.producer_prefetch or a.activation_prefetch or a.bounded_activation_offsets or a.split_consumer_roles):p.error('--selector-producer requires --producer-prefetch alone')
root=pathlib.Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
x=next(x for x in json.load(open(a.build/'compile_commands.json')) if x['file'].endswith('/mmb.cu'));a.bounded_activation_offsets=a.bounded_activation_offsets or a.split_consumer_roles;a.activation_prefetch=a.activation_prefetch or a.bounded_activation_offsets;original=pathlib.Path(x['file']);text=original.read_text();start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=text.index('\ntemplate <',start+10);ref=text[start:end].replace('void mmb_tile_gemm_glu(', 'void reference_tile_gemm_glu(',1);ep=ref.index('    float * stg =')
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
 if a.selector_producer:
  begin=extra.index('  const auto*grid=');end=extra.index('\n };',begin)
  extra=extra[:begin]+'''  const uint4 selectors=iq2_selector_grid[(q.x>>(8*il))&255];
  const uint4 signs=iq2_selector_sign[(q.y>>(7*il))&127];
  const float d=float(__builtin_bit_cast(_Float16,uint16_t(scale_bits)))*(0.5f+(q.y>>28))*0.25f;
  const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16);
  const uint32_t hi=uint32_t(q4x_f2bf(d*43.f));
  const uint4 packet=make_uint4(
   __builtin_amdgcn_perm(hi,lo,selectors.x)^signs.x,
   __builtin_amdgcn_perm(hi,lo,selectors.y)^signs.y,
   __builtin_amdgcn_perm(hi,lo,selectors.z)^signs.z,
   __builtin_amdgcn_perm(hi,lo,selectors.w)^signs.w);
  *reinterpret_cast<uint4*>(dst+row*LS+il*8)=packet;'''+extra[end:]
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

if a.split_consumer_roles:
 probe=probe.replace('__launch_bounds__(384,1)','__launch_bounds__(640,1)')
 probe=probe.replace('probe_v8f cg[2][4],cu[2][4];','probe_v8f cg[2][4];')
 probe=probe.replace('{cg[i][j]=probe_v8f{};cu[i][j]=probe_v8f{};}','{cg[i][j]=probe_v8f{};}')
 probe=probe.replace('wave=ctid/32,lane=ctid&31','role=ctid/256,wave=(ctid/32)%8,lane=ctid&31')
 start=probe.index('     const probe_v16s gf=')
 end=probe.index('#pragma unroll\n     for(int j=0;j<4;',start)
 probe=probe[:start]+"     const uint16_t *ap=(role?au:ag)+off;\n     const probe_v16s gf=__builtin_bit_cast(probe_v16s,(uint4[2]){*reinterpret_cast<const uint4 *>(ap),*reinterpret_cast<const uint4 *>(ap+8)});\n"+probe[end:]
 probe=probe.replace('      cu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf[j],uf,cu[i][j]);','')
 probe=probe.replace('out_g[size_t(col)*arows+row]=cg[i][j][e];out_u[size_t(col)*arows+row]=cu[i][j][e];','(role?out_u:out_g)[size_t(col)*arows+row]=cg[i][j][e];')
 host=(root/'bench/compact_gu_wave_specialized_host.inc').read_text().replace('<<<E,384>>>','<<<E,640>>>')
 (out/'host.inc').write_text(host)
else:
 host=None
if a.selector_producer:
 host=(root/'bench/compact_gu_wave_specialized_host.inc').read_text()
 needle='32+GGML_TYPE_IQ2_XXS,true,true>'
 assert host.count(needle)==1
 host=host.replace(needle,'32+GGML_TYPE_IQ2_XXS,true,true,true>')
 (out/'host.inc').write_text(host)
source=out/'control.cu';source.write_text(text+'\n'+ref+'\n'+probe+'\n#include "'+str(out/'host.inc' if host is not None else root/'bench/compact_gu_wave_specialized_host.inc')+'"\n')
cmd=shlex.split(x['command']);cmd[cmd.index('-o')+1]=str(out/'control.o');cmd[cmd.index('-c')+1]=str(source);cmd+=['-I'+str(original.parent)]
lib=a.build/'runtime/deps/llama.cpp/ggml/src';link=[cmd[0],'--offload-arch=gfx1151',str(out/'control.o'),'-L'+str(lib/'ggml-hip'),'-l:libggml-hip.so.0','-L'+str(lib),'-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(lib/'ggml-hip')+':'+str(lib)+':/opt/rocm/lib','-o',str(out/'control')]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'original_mmb_sha256':hashlib.sha256(text.encode()).hexdigest(),'scope':'rawF32GU botharms;256independentquantweighttiles; source/build only, noGPU','current_selector_both_arms':a.selector_producer},indent=2)+'\n')
if a.build_now:
 with (out/'compile.log').open('w') as f:subprocess.run(cmd,cwd=x['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
print(out/'plan.json')
