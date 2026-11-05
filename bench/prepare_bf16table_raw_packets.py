#!/usr/bin/env python3
"""Source-only named-uint2 packet lifetime control derived from frozen AoSoA TU.
No compiler or GPU invocation. No layout/math/validity/WMMA changes.
"""
import argparse, hashlib, json, pathlib, re
p=argparse.ArgumentParser();p.add_argument('--baseline',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
base=a.baseline.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
source=base/'nibble-actual.cu'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='fb6cd5bfe4a63a4e61519f988a6114262de51cd182c3dc64a230123555eceba5', 'unexpected frozen AoSoA source'
s=source.read_text();start=s.index('__device__ __forceinline__ void nibble_tile_gemm_glu(');end=s.rindex('\n#include');h=s[start:end]
def once(old,new):
 global h
 assert h.count(old)==1,(old,h.count(old));h=h.replace(old,new)
once('using packets = uint32_t __attribute__((ext_vector_type(IQ2_ROWS))); packets iq2_g{},iq2_u{},iq2_gl{},iq2_gh{},iq2_ul{},iq2_uh{};', 'static_assert(IQ2_ROWS==4, "bounded BM128 packet-lifetime control");\n    '+ '\n    '.join(f'uint32_t gc{i}=0,uc{i}=0; uint2 gt{i}{{}},ut{i}{{}};' for i in range(4)))
lo=h.index('#pragma unroll\n for(int i=0;i<IQ2_ROWS;i++) {');hi=h.index('\n}\n#endif',lo)
load=[]
for i in range(4):
 load.append(''' { const int row=tid/8+%d*(MMB_NT/8), il=(tid&7)>>1,group=(row&3)*2+(tid&1);
  gc%d=uc%d=0;gt%d=ut%d=make_uint2(0,0);
  if(row<BM && row<a_rows){
   const auto *pg=reinterpret_cast<const NibbleBlock*>(Wg)+size_t(row/4)*(K/MMB_BK)+ks;
   const auto *pu=reinterpret_cast<const NibbleBlock*>(Wu)+size_t(row/4)*(K/MMB_BK)+ks;
   gc%d=pg->codes[(row&3)*8+(tid&1)*4+il];uc%d=pu->codes[(row&3)*8+(tid&1)*4+il];
   gt%d=pg->table[group];ut%d=pu->table[group];
  }
 }'''%(i,i,i,i,i,i,i,i,i))
h=h[:lo]+'\n'.join(load)+h[hi:]
lo=h.index('#pragma unroll\n for(int i=0;i<IQ2_ROWS;i++){');hi=h.index('\n} else\n#endif',lo)
store=[]
for i in range(4):
 store.append(''' { const int row=tid/8+%d*(MMB_NT/8),il=(tid&7)>>1;
  if(row<BM){
   nibble_store8(gc%d,gt%d,Ag+row*MMB_LDS_STRIDE+(tid&1)*32+il*8);
   nibble_store8(uc%d,ut%d,Au+row*MMB_LDS_STRIDE+(tid&1)*32+il*8);
  }
 }'''%(i,i,i,i,i))
h=h[:lo]+'\n'.join(store)+h[hi:]
assert 'iq2_gl' not in h and 'iq2_gh' not in h
s=s[:start]+h+s[end:]
# Retain frozen include paths and supporting fixture bytes; no mutable regenerated inputs.
includes={}
for name in re.findall(r'#include "([^"]+)"',s):
 f=pathlib.Path(name);f=f if f.is_absolute() else base/f
 if f.is_file():includes[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
(out/'raw-packets.cu').write_text(s)
receipt={'baseline_source':str(source),'baseline_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'generated_sha256':hashlib.sha256(s.encode()).hexdigest(),'include_sha256':includes,'scope':'source only; named raw uint2 LUT packets, all four guarded row groups; same codes/layout/zero-invalid/WMMA/epilogue/fallback','isa_gate':['No private/scratch regression; report registers/occupancy.','LUT load results must remain unconsumed through current WMMA, with no component-copy-driven early vmcnt drains.','Named tuples do not guarantee lowering; if compiler recreates early copies, mechanism was not achieved.','No removal of required waits or inline-assembly asynchronous-result assumptions.']}
(out/'source-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
