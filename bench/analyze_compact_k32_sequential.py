#!/usr/bin/env python3
"""Offline exact original function preservation and fixed resource gates."""
import hashlib,json,pathlib,re,subprocess,sys,yaml
from elftools.elf.elffile import ELFFile
out=pathlib.Path(sys.argv[1]);plan=json.loads((out/'plan.json').read_text());base=pathlib.Path(plan['baseline_ELF']);candidate=out/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.out'
def funcs(p):
 with p.open('rb')as f:
  e=ELFFile(f);r={}
  for s in e.get_section_by_name('.symtab').iter_symbols():
   if s['st_info']['type']=='STT_FUNC' and s['st_size']and isinstance(s['st_shndx'],int):
    sec=e.get_section(s['st_shndx']);i=s['st_value']-sec['sh_addr'];r[s.name]=sec.data()[i:i+s['st_size']]
  return r
x,y=funcs(base),funcs(candidate);raw_changed=[k for k in x if k not in y or x[k]!=y[k]]
def objects(path):
 with path.open('rb')as f:
  e=ELFFile(f);result=[]
  for v in e.get_section_by_name('.symtab').iter_symbols():
   if v['st_info']['type']=='STT_OBJECT'and v['st_size']and isinstance(v['st_shndx'],int):
    sec=e.get_section(v['st_shndx']);start=v['st_value']-sec['sh_addr'];result.append((v['st_value'],v['st_size'],v.name,hashlib.sha256(sec.data()[start:start+v['st_size']]).hexdigest()))
  return result
def normalized(path,name,table):
 text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--disassemble-symbols='+name,str(path)],text=True)
 lines=[(line.split('//')[0].strip(),int(re.search(r'// ([0-9A-F]+):',line)[1],16))for line in text.splitlines()if re.search(r'// ([0-9A-F]+):',line)]
 norm=[];rel=[]
 for i,(op,pc)in enumerate(lines):
  match=re.fullmatch(r's_add_u32 (s[0-9]+), \1, (0x[0-9a-f]+)',op)
  if match and i and lines[i-1][0].startswith('s_getpc_b64 ')and i+1<len(lines)and lines[i+1][0].startswith('s_addc_u32 '):
   low=int(match[2],16);signed=low-2**32 if low>=2**31 else low;target=lines[i-1][1]+4+signed
   found=[(name,target-start,digest)for start,size,name,digest in table if start<=target<start+size]
   if found:
    identity=sorted(found);op='s_add_u32 '+match[1]+', '+match[1]+', RESOLVED_OBJECT'+str(identity);rel.append({'instruction_PC':pc,'target':target,'object':identity})
  norm.append(op)
 return norm,rel
changed=[];relocations=[];bt,ct=objects(base),objects(candidate)
for name in raw_changed:
 if name not in y:changed.append(name);continue
 bn,br=normalized(base,name,bt);cn,cr=normalized(candidate,name,ct)
 if bn!=cn:changed.append(name)
 else:relocations.append({'function':name,'resolved_object_sites':len(br),'baseline':br,'candidate':cr})
(out/'resolved-relocations.json').write_text(json.dumps(relocations,indent=2)+'\n')
raw=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(candidate)],text=True);(out/'metadata.txt').write_text(raw);meta=yaml.safe_load(raw.split('AMDGPU Metadata:',1)[1].split('...',1)[0].strip());kernels=meta['amdhsa.kernels'];new=[k for k in kernels if 'compact_k32_sequential' in k['.name']];assert len(new)==2
wanted=['.vgpr_count','.sgpr_count','.group_segment_fixed_size','.private_segment_fixed_size','.vgpr_spill_count','.sgpr_spill_count','.wavefront_size','.max_flat_workgroup_size'];records=[]
for k in new:
 r={'name':k['.name'],**{s:k.get(s)for s in wanted}};records.append(r)
 text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--disassemble-symbols='+k['.name'],str(candidate)],text=True);(out/('up.s'if 'ILb1E'in k['.name'] else'gate.s')).write_text(text);r['static_WMMA']=text.count('v_wmma_f32_16x16x16_bf16')
resource=all(k['.group_segment_fixed_size']==20480 and k['.private_segment_fixed_size']==0 and k.get('.vgpr_spill_count',0)==0 and k.get('.sgpr_spill_count',0)==0 and k['.wavefront_size']==32 and k['.max_flat_workgroup_size']==256 for k in new)
r={'scope':'CPU/source/compiler only; no GPU','all_existing_functions_exact':not changed,'existing_functions':len(x),'changed_existing_functions':changed,'raw_relocated_functions':len(raw_changed),'resolved_relocation_functions':len(relocations),'normalization':'Only immediate s_add_u32 after s_getpc with following s_addc; resolved target must identify SAME existing object name, byteoffset and full-object SHA256' ,'candidates':records,'resource_gate_pass':resource,'compile_gate_pass':resource and not changed,'baseline_ELF_SHA256':hashlib.sha256(base.read_bytes()).hexdigest(),'candidate_ELF_SHA256':hashlib.sha256(candidate.read_bytes()).hexdigest(),'decision':'module occupancy query only after independent CPU proof/review; no math/timing'};(out/'compile-gate.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
