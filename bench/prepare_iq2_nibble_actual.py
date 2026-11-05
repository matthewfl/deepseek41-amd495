#!/usr/bin/env python3
"""Source-only by default: actual-roster hot48 IQ2 lossless nibble control."""
import argparse, pathlib, json, hashlib, re
p=argparse.ArgumentParser();p.add_argument('--baseline',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1];base=a.baseline.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
s=(base/'q2-register.cu').read_text();s=s[:s.rindex('#include "')]
lo=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4, typename XRowFn, typename DRowFn>');hi=s.index('\n}',lo)+2
h=s[lo:hi].replace('mmb_tile_gemm_glu(', 'nibble_tile_gemm_glu(',1)
assert h.count('uint2 iq2_g[IQ2_ROWS], iq2_u[IQ2_ROWS]; half iq2_gd[IQ2_ROWS], iq2_ud[IQ2_ROWS];')==1
h=h.replace('uint2 iq2_g[IQ2_ROWS], iq2_u[IQ2_ROWS]; half iq2_gd[IQ2_ROWS], iq2_ud[IQ2_ROWS];','using packets = uint32_t __attribute__((ext_vector_type(IQ2_ROWS))); using scales = float __attribute__((ext_vector_type(IQ2_ROWS))); packets iq2_g{},iq2_u{}; scales iq2_gd{},iq2_ud{};')
lo=h.index('if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS)');hi=h.index('\n#endif',lo)
h=h[:lo]+'''if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
 for(int i=0;i<IQ2_ROWS;i++) {
  const int row=tid/8+i*(MMB_NT/8), il=(tid&7)>>1, group=(ks&3)*2+(tid&1);
  uint32_t g=0,u=0;float gd=0,ud=0;
  if(row<BM && row<a_rows){
   const auto *pg=reinterpret_cast<const NibbleBlock*>(Wg+size_t(row)*wrow_bytes)+ks/4;
   const auto *pu=reinterpret_cast<const NibbleBlock*>(Wu+size_t(row)*wrow_bytes)+ks/4;
   g=pg->codes[group*4+il];u=pu->codes[group*4+il];gd=pg->scale[group];ud=pu->scale[group];
  }
  iq2_g[i]=g;iq2_u[i]=u;iq2_gd[i]=gd;iq2_ud[i]=ud;
 }
}'''+h[hi:]
lo=h.index('if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS)',h.index('auto store_lds'))
hi=h.index('\n#endif',lo)
h=h[:lo]+'''if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
 for(int i=0;i<IQ2_ROWS;i++){
  const int row=tid/8+i*(MMB_NT/8),il=(tid&7)>>1;
  if(row<BM){
   const uint32_t gc=iq2_g[i],uc=iq2_u[i];const float gd=iq2_gd[i],ud=iq2_ud[i];
   nibble_store8(gc,gd,Ag+row*MMB_LDS_STRIDE+(tid&1)*32+il*8);
   nibble_store8(uc,ud,Au+row*MMB_LDS_STRIDE+(tid&1)*32+il*8);
  }
 }
} else'''+h[hi:]
common=(root/'runtime/deps/llama.cpp/ggml/src/ggml-common.h').read_text()
arrays=''
for typ,name,n in [('uint64_t','iq2xxs_grid',256),('uint8_t','ksigns_iq2xs',128)]:
 body=re.search(r'GGML_TABLE_BEGIN\('+typ+r', '+name+r', '+str(n)+r'\)(.*?)GGML_TABLE_END',common,re.S).group(1)
 arrays+=f'static const {typ} host_{name}[{n}]={{'+body+'};\n'
s+='\n'+arrays+'\nnamespace {\n'+(root/'bench/iq2_nibble_device.inc').read_text()+'\n'+h+'\n}\n#include "'+str(root/'bench/iq2_nibble_actual.inc')+'"\n'
(out/'nibble-actual.cu').write_text(s)
plan=json.loads((base/'plan.json').read_text())
cmd=[x.replace(str(base),str(out)).replace('q2-register.cu','nibble-actual.cu').replace('q2-register.o','nibble-actual.o') for x in plan['compile']]
link=[x.replace(str(base),str(out)).replace('q2-register.o','nibble-actual.o').replace('q2-register-actual-ffn','nibble-actual') for x in plan['link']]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'source_sha256':hashlib.sha256(s.encode()).hexdigest(),'include_hashes':{str(root/'bench'/n):hashlib.sha256((root/'bench'/n).read_bytes()).hexdigest() for n in ['iq2_nibble_device.inc','iq2_nibble_actual.inc']},'baseline_sha256':hashlib.sha256((base/'q2-register.cu').read_bytes()).hexdigest(),'scope':'source only; no build/GPU; 707788800B hot48 owner; same Q2 SSA both arms; same original GU geometries'},indent=2)+'\n')
print(out/'plan.json')
