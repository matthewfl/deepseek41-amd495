#!/usr/bin/env python3
"""Offline current-baseline identity and exact-palette compiler gate."""
import argparse,collections,hashlib,json,pathlib,re,struct
from elftools.elf.elffile import ELFFile
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('artifact',type=pathlib.Path);a=ap.parse_args();p=a.artifact.resolve();source=p/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.s';s=source.read_text();old=(pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.s').read_text()
def body(text,name):
 sym,=re.findall(r'(?m)^(_ZN\S*'+name+r'\S*ILi128ELi128ELi32ELi64ELi42ELb0EE\S*):\s*',text);x=text[text.index(sym+':'):];return sym,x[:x.index('.Lfunc_end')]
def ops(x):
 v=[]
 for line in x.splitlines():
  line=line.split(';')[0].strip()
  if re.match(r'^(s_|v_|ds_|flat_|global_|buffer_|scratch_)',line):v.append(re.sub(r'\.LBB\d+_', '.LBB_',re.sub(r'\s+',' ',line)))
 return v
base,b=body(s,'mmb_routed_kernel');_,oldb=body(old,'mmb_routed_kernel');candidate,c=body(s,'q2_exact_palette_routed_kernel');assert ops(b)==ops(oldb) and len(ops(b))==4271
assert not any(o.startswith(('v_fma','v_mul_f32','v_cvt_f32_f16','ds_bpermute','ds_swizzle','scratch_'))for o in ops(c))
rounds=[i for i,o in enumerate(ops(c))if o.startswith('v_add3_u32')and'0x7fff'in o];wmma=[i for i,o in enumerate(ops(c))if o.startswith('v_wmma')];assert min(rounds)>max(wmma)
result={'baseline_function_matches_current_c382_after_local_label_normalization':True,'arms':{},'remaining_RNE_scope':'all128 static rounds appear after last static WMMA in output conversion branches, not weight decoder','GPU_execution':False}
with(p/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out').open('rb')as f:
 elf=ELFFile(f);symtab=elf.get_section_by_name('.symtab')
 for role,name,text in [('baseline',base,b),('candidate',candidate,c)]:
  kd,=list({t['st_value']:t for t in symtab.iter_symbols()if t.name==name+'.kd'}.values());sec=elf.get_section(kd['st_shndx']);raw=sec.data()[kd['st_value']-sec['sh_addr']:][:64];rsrc1=struct.unpack_from('<I',raw,48)[0]
  meta=s[s.rfind('.group_segment_fixed_size:',0,s.index('.name:           '+name)):];meta=meta[:meta.index('    .workgroup_processor_mode: 1')]
  fields={k:int(v)for k,v in re.findall(r'\.(group_segment_fixed_size|private_segment_fixed_size|vgpr_count|sgpr_count|vgpr_spill_count|sgpr_spill_count):\s*(\d+)',meta)}
  assert fields['group_segment_fixed_size']==36864 and fields['private_segment_fixed_size']==fields['vgpr_spill_count']==fields['sgpr_spill_count']==0
  encoded=((rsrc1&63)+1)*8;assert encoded==224
  values=ops(text);counts=collections.Counter(o.split()[0]for o in values)
  result['arms'][role]={'symbol':name,'metadata':fields,'RSRC1_hex':hex(rsrc1),'encoded_VGPR_eight_word_units':encoded,'static_instruction_entries':len(values),'nonmatrix_VALU':sum(v for k,v in counts.items()if k.startswith('v_')and'wmma'not in k),'RNE_add3':sum(o.startswith('v_add3_u32')and'0x7fff'in o for o in values),'opcode_counts':dict(counts)}
assert [o.split()[0]for o in ops(b)if o.startswith('v_wmma')]==[o.split()[0]for o in ops(c)if o.startswith('v_wmma')]
result['gate_PASS']=True;result['scope']='Compile/source only; no producer numerical qualification, charged timing or physical admission claim.';result['pins']={str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in [p/'candidate.cu',source,p/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out']}
(p/'compile-gate.json').write_text(json.dumps(result,indent=2)+'\n');print('PASS current baseline identity, no float weight decode or lane exchange, same encoded resources')
