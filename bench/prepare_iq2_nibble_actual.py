#!/usr/bin/env python3
"""Source-only by default: actual-roster hot48 IQ2 lossless nibble control."""
import argparse, pathlib, json, hashlib, re
p=argparse.ArgumentParser();p.add_argument('--baseline',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--bf16-tables',action='store_true');p.add_argument('--aosoa',action='store_true');a=p.parse_args()
assert not a.aosoa or a.bf16_tables,'AoSoA requires BF16 tables'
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
device_name='iq2_nibble_device.inc';host_path=root/'bench/iq2_nibble_actual.inc'
if a.bf16_tables:
 device_name='iq2_bf16table_device.inc'
 def once(text,old,new):
  assert text.count(old)==1,(old,text.count(old))
  return text.replace(old,new)
 h=once(h,'using scales = float __attribute__((ext_vector_type(IQ2_ROWS))); packets iq2_g{},iq2_u{}; scales iq2_gd{},iq2_ud{};', 'packets iq2_g{},iq2_u{},iq2_gl{},iq2_gh{},iq2_ul{},iq2_uh{};')
 h=once(h,'uint32_t g=0,u=0;float gd=0,ud=0;','uint32_t g=0,u=0,gl=0,gh=0,ul=0,uh=0;')
 h=once(h,'gd=pg->scale[group];ud=pu->scale[group];','gl=pg->table[group].x;gh=pg->table[group].y;ul=pu->table[group].x;uh=pu->table[group].y;')
 h=once(h,'iq2_gd[i]=gd;iq2_ud[i]=ud;','iq2_gl[i]=gl;iq2_gh[i]=gh;iq2_ul[i]=ul;iq2_uh[i]=uh;')
 h=once(h,'const float gd=iq2_gd[i],ud=iq2_ud[i];','const uint32_t gl=iq2_gl[i],gh=iq2_gh[i],ul=iq2_ul[i],uh=iq2_uh[i];const uint2 gd=make_uint2(gl,gh),ud=make_uint2(ul,uh);')
 host=host_path.read_text()
 lo=host.index(' Allocation perm(4096*4);');hi=host.index(' // All 256 grids',lo)
 host=host[:lo]+''' Allocation perm(64*4);nibble_perm_oracle<<<1,64>>>((uint32_t*)perm.p);std::vector<uint32_t>p(64);CK(hipMemcpy(p.data(),perm.p,perm.bytes,hipMemcpyDeviceToHost));const uint16_t levels[4]={0x0080,0x1234,0x3f80,0};
 for(int i=0;i<64;i++){unsigned a=i&7,b=i>>3;uint32_t expected=uint32_t(levels[a&3]^((a&4)<<13))|uint32_t(levels[b&3]^((b&4)<<13))<<16;if(p[i]!=expected)throw std::runtime_error("independent BF16 pair permute/sign oracle");}
'''+host[hi:]
 host=once(host,'memcpy(&d_bits,&b[kb].d,sizeof(d_bits));float scale=', 'memcpy(&d_bits,&b[kb].d,sizeof(d_bits));if((d_bits&0x7c00)==0x7c00)throw std::runtime_error("nonfinite actual F16 scale unsupported by benchmark");float scale=')
 host=once(host,'z.scale=d;','z.table=make_uint2(uint32_t(ggml_fp32_to_bf16(d*8.f).bits)|uint32_t(ggml_fp32_to_bf16(d*25.f).bits)<<16,uint32_t(ggml_fp32_to_bf16(d*43.f).bits));')
 lo=host.index('if(memcmp(&scale,&z.scale[group],4))');hi=host.index('for(int il=0;il<4;il++)if(z.codes',lo)
 host=host[:lo]+'''const uint2 expected=make_uint2(uint32_t(ggml_fp32_to_bf16(scale*8.f).bits)|uint32_t(ggml_fp32_to_bf16(scale*25.f).bits)<<16,uint32_t(ggml_fp32_to_bf16(scale*43.f).bits));if(expected.x!=z.table[group].x||expected.y!=z.table[group].y){printf("INVERSE_TABLE slot%d expert%d role%d row%d block%d group%d d_bits%04x expected%08x/%08x actual%08x/%08x\\n",slot,hot[slot],role,m,kb,group,unsigned(d_bits),expected.x,expected.y,z.table[group].x,z.table[group].y);throw std::runtime_error("inverse BF16 magnitude table bits");}'''+host[hi:]
 host=host.replace('707788800','849346560').replace('independent_perm4096','independent_valid_signed_pairs36_padding_pairs28').replace('inverse_codes_scale_bits_exact1','inverse_codes_BF16_table_bits_exact1')
 host_path=out/'bf16table-actual.inc'
 if a.aosoa:
  from iq2_bf16table_aosoa import transform,validate_layout
  h,device,host=transform(h,(root/'bench'/device_name).read_text(),host)
  (out/'aosoa-layout.json').write_text(json.dumps(validate_layout(),indent=2)+'\n')
  device_path=out/'bf16table-aosoa-device.inc';device_path.write_text(device)
 else:device_path=root/'bench'/device_name
 host_path.write_text(host)
if not a.bf16_tables:device_path=root/'bench'/device_name
common=(root/'runtime/deps/llama.cpp/ggml/src/ggml-common.h').read_text()
arrays=''
for typ,name,n in [('uint64_t','iq2xxs_grid',256),('uint8_t','ksigns_iq2xs',128)]:
 body=re.search(r'GGML_TABLE_BEGIN\('+typ+r', '+name+r', '+str(n)+r'\)(.*?)GGML_TABLE_END',common,re.S).group(1)
 arrays+=f'static const {typ} host_{name}[{n}]={{'+body+'};\n'
s+='\n'+arrays+'\nnamespace {\n'+device_path.read_text()+'\n'+h+'\n}\n#include "'+str(host_path)+'"\n'
(out/'nibble-actual.cu').write_text(s)
plan=json.loads((base/'plan.json').read_text())
cmd=[x.replace(str(base),str(out)).replace('q2-register.cu','nibble-actual.cu').replace('q2-register.o','nibble-actual.o') for x in plan['compile']]
link=[x.replace(str(base),str(out)).replace('q2-register.o','nibble-actual.o').replace('q2-register-actual-ffn','nibble-actual') for x in plan['link']]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'link':link,'source_sha256':hashlib.sha256(s.encode()).hexdigest(),'include_hashes':{str(root/'bench'/n):hashlib.sha256((root/'bench'/n).read_bytes()).hexdigest() for n in [device_name,'iq2_nibble_actual.inc']},'baseline_sha256':hashlib.sha256((base/'q2-register.cu').read_bytes()).hexdigest(),'generated_host_sha256':hashlib.sha256(host_path.read_bytes()).hexdigest(),'aosoa_four_rows_K64':a.aosoa,'device_source_sha256':hashlib.sha256(device_path.read_bytes()).hexdigest(),'representation_bytes':192 if a.bf16_tables else 160,'scope':'source only; no build/GPU; same Q2 SSA both arms; same original GU geometries; full transient pack every invocation'},indent=2)+'\n')
print(out/'plan.json')
