#!/usr/bin/env python3
"""Offline fixed Q2 palette resource/decoder gate; never loads a GPU module."""
import argparse,collections,hashlib,json,pathlib,re,struct
from elftools.elf.elffile import ELFFile
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('artifact',type=pathlib.Path);a=ap.parse_args();p=a.artifact.resolve();s=(p/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.s').read_text();result={}
with(p/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out').open('rb')as f:
 elf=ELFFile(f);symbols=elf.get_section_by_name('.symtab')
 for role,name in [('baseline','mmb_routed_kernel'),('candidate','q2_quad_palette_routed_kernel')]:
  sym,=re.findall(r'(?m)^(_ZN\S*'+name+r'\S*ILi128ELi128ELi32ELi64ELi42ELb0EE\S*):\s*',s)
  x=s[s.index(sym+':'):];x=x[:x.index('.Lfunc_end')];(p/(role+'-function.s')).write_text(x)
  blocks={int(n):body for n,body in re.findall(r'(?m)^\.LBB\d+_(\d+):([^\n]*(?:\n(?!\.LBB).*)*)',x)}
  # Same source-derived blocks, four repeated packet/row bodies. Require the
  # exact expected arithmetic/selector signatures; refuse changed CFG versions.
  region='\n'.join(blocks[n]for n in [117,165,166,167]);ops=re.findall(r'^\s+([a-z][\w.]*)\s',region,re.M);c=collections.Counter(ops)
  rne=sum('v_add3_u32'in l and '0x7fff'in l for l in region.splitlines());assert rne==(32 if role=='baseline' else 8)
  meta=s[s.rfind('.group_segment_fixed_size:',0,s.index('.name:           '+sym)):];meta=meta[:meta.index('    .workgroup_processor_mode: 1')]
  fields={k:int(v)for k,v in re.findall(r'\.(group_segment_fixed_size|private_segment_fixed_size|sgpr_count|vgpr_count|sgpr_spill_count|vgpr_spill_count):\s*(\d+)',meta)}
  kd,=list({t['st_value']:t for t in symbols.iter_symbols()if t.name==sym+'.kd'}.values());section=elf.get_section(kd['st_shndx']);off=kd['st_value']-section['sh_addr'];raw=section.data()[off:off+64];assert len(raw)==64;rsrc1=struct.unpack_from('<I',raw,48)[0]
  result[role]={'symbol':sym,'metadata':fields,'descriptor_RSRC1_hex':hex(rsrc1),'descriptor_VGPR_field':rsrc1&63,'descriptor_VGPR_eight_word_units':((rsrc1&63)+1)*8,'repeated_decoder_blocks':[117,165,166,167],'decoder_VALU':sum(v for k,v in c.items()if k.startswith('v_')and'wmma'not in k),'decoder_RNE_rounds':rne,'decoder_FMA':sum(v for k,v in c.items()if k.startswith('v_fma')),'decoder_cross_lane_LDS':sum(v for k,v in c.items()if k.startswith(('ds_bpermute','ds_swizzle'))),'decoder_static_entries':len(ops),'decoder_opcode_counts':dict(c),'whole_function_WMMA_opcodes':re.findall(r'^\s+(v_wmma\w*)\s',x,re.M)}
b=result['baseline'];c=result['candidate'];assert b['metadata']['group_segment_fixed_size']==c['metadata']['group_segment_fixed_size']==36864
for arm in [b,c]:assert arm['metadata']['private_segment_fixed_size']==arm['metadata']['vgpr_spill_count']==arm['metadata']['sgpr_spill_count']==0
assert b['whole_function_WMMA_opcodes']==c['whole_function_WMMA_opcodes'] and len(b['whole_function_WMMA_opcodes'])==32
assert b['descriptor_VGPR_eight_word_units']==224 and c['descriptor_VGPR_eight_word_units']<=224
result['decoder_VALU_reduction']=1-c['decoder_VALU']/b['decoder_VALU'];result['decoder_VALU_plus_cross_lane_entry_reduction']=1-(c['decoder_VALU']+c['decoder_cross_lane_LDS'])/b['decoder_VALU']
result['gate_PASS']=result['decoder_VALU_reduction']>=.2 and c['decoder_RNE_rounds']<=.75*b['decoder_RNE_rounds'];assert result['gate_PASS']
result['scope']='Static repeated decoder blocks only, not a dynamic wall fraction; added LDS cross-lane instructions have different latency/pipe costs. Descriptor is not achieved occupancy.'
result['pins']={str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in [p/'candidate.cu',p/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out',p/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.s']};result['GPU_execution']=False
(p/'compile-gate.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k not in ['baseline','candidate','pins']},indent=2))
