#!/usr/bin/env python3
"""Verify private full-module isolation and native prefix/body identity offline."""
import argparse,hashlib,json,pathlib,re,subprocess
from elftools.elf.elffile import ELFFile
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('artifact',type=pathlib.Path);a=ap.parse_args();p=a.artifact.resolve();plan=json.loads((p/'plan.json').read_text());production=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.out';candidate=p/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out';prefix=pathlib.Path(plan['decoder'])/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(path):
 with path.open('rb')as f:
  elf=ELFFile(f);funcs={};objects=[]
  for s in elf.get_section_by_name('.symtab').iter_symbols():
   if not s['st_size']or not isinstance(s['st_shndx'],int):continue
   sec=elf.get_section(s['st_shndx']);off=s['st_value']-sec['sh_addr'];data=sec.data()[off:off+s['st_size']]
   if s['st_info']['type']=='STT_FUNC':funcs[s.name]=data
   if s['st_info']['type']=='STT_OBJECT':objects.append((s['st_value'],s['st_size'],s.name,hashlib.sha256(data).hexdigest()))
  return funcs,objects
cache={}
def normalized(path,name,objects):
 if path not in cache:cache[path]=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d',str(path)],text=True)
 text=cache[path];m=re.search(r'(?m)^([0-9a-f]+) <'+re.escape(name)+r'>:\n',text);assert m,name;text=text[m.end():];m=re.search(r'(?m)^[0-9a-f]+ <',text);text=text[:m.start()]if m else text
 lines=[(line.split('//')[0].strip(),int(re.search(r'// ([0-9A-F]+):',line)[1],16))for line in text.splitlines()if re.search(r'// ([0-9A-F]+):',line)];out=[];rel=[]
 for i,(op,pc)in enumerate(lines):
  match=re.fullmatch(r's_add_u32 (s[0-9]+), \1, (0x[0-9a-f]+)',op)
  if match and i and lines[i-1][0].startswith('s_getpc_b64 ')and i+1<len(lines)and lines[i+1][0].startswith('s_addc_u32 '):
   n=int(match[2],16);n=n-2**32 if n>=2**31 else n;target=lines[i-1][1]+4+n;found=[(target-start,size,digest)for start,size,name,digest in objects if start<=target<start+size]
   if found:op='s_add_u32 '+match[1]+', '+match[1]+', RESOLVED_DATA'+str(sorted(set(found)));rel.append({'PC':pc,'target':target,'identities':found})
  out.append(op)
 return out,rel
bf,bo=read(production);cf,co=read(candidate);pf,po=read(prefix);assert set(bf)<=set(cf);extra=sorted(set(cf)-set(bf));assert extra==['native_pair_cache_init'],extra
unchanged=[];native=[]
for name,body in bf.items():
 if 'ds41_bulk_native_gate_up'in name or 'ds41_bulk_native_project'in name:
  assert name in pf;left,lr=normalized(prefix,name,po);right,rr=normalized(candidate,name,co);assert left==right,('native prefix mismatch',name);native.append({'name':name,'prefix_body_identity_after_proven_data_relocation':True,'prefix_relocations':lr,'candidate_relocations':rr})
 elif body!=cf[name]:
  left,lr=normalized(production,name,bo);right,rr=normalized(candidate,name,co);assert left==right,('non-native body changed',name);unchanged.append({'name':name,'baseline_relocations':lr,'candidate_relocations':rr})
assert len(native)==4
out={'PASS':True,'production_module_sha256':sha(production),'candidate_module_sha256':sha(candidate),'prefix_candidate_module_sha256':sha(prefix),'production_functions':len(bf),'candidate_functions':len(cf),'additional_functions':extra,'raw_identical_non_native_functions':len(bf)-4-len(unchanged),'non_native_proven_relocation_only':unchanged,'all_four_native_prefix_identity':native,'rule':'Only getpc/add/addc immediate relocations may normalize to the same target offset, complete data-object size and full byte SHA256; all other instructions/operands must match. Object aliases may have different names.','scope':'Offline fullmodule isolation, not GPU correctness, owner admission or performance.'};(p/'module-isolation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k not in ['non_native_proven_relocation_only','all_four_native_prefix_identity']}))
