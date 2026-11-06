#!/usr/bin/env python3
"""Offline isolated native prefetch resources and non-BIG symbol identity."""
import hashlib,json,pathlib,subprocess,sys,re
from elftools.elf.elffile import ELFFile
p=pathlib.Path(sys.argv[1]);baseline=pathlib.Path.home()/'.cache/ds41-runs/native-raw-prefetch/baseline.hsaco';lib=pathlib.Path('/opt/rocm/lib/llvm/bin')
def cmd(a,out=None):
 r=subprocess.run(a,check=True,stdout=subprocess.PIPE,text=True)
 if out:out.write_text(r.stdout)
 return r.stdout
cmd(['objcopy','--dump-section','.hip_fatbin='+str(p/'fatbin'),str(p/'mmb-native-raw-prefetch.o')])
cmd([str(lib/'clang-offload-bundler'),'-unbundle','-type=o','-targets=hipv4-amdgcn-amd-amdhsa--gfx1151','-input='+str(p/'fatbin'),'-output='+str(p/'gfx1151.hsaco')])
notes=cmd([str(lib/'llvm-readobj'),'--notes',str(p/'gfx1151.hsaco')],p/'resources.txt');resources=[]
for b in notes.split('  - .args:'):
 m=re.search(r'\.name:\s+(\S*ds41_bulk_native_gate_up\S*)',b)
 if m:
  d={'name':m[1]}
  for k in ['vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count']:d[k]=int(re.search(r'\.'+k+r':\s+(\d+)',b)[1])
  resources.append(d)
def functions(path):
 with path.open('rb')as f:
  e=ELFFile(f);out={}
  for s in e.get_section_by_name('.symtab').iter_symbols():
   if s['st_info']['type']!='STT_FUNC' or not s['st_size']:continue
   sec=e.get_section(s['st_shndx']);off=s['st_value']-sec['sh_addr'];data=sec.data()[off:off+s['st_size']];out[s.name]=data
  return out
b=functions(baseline);c=functions(p/'gfx1151.hsaco');big=next(x['name']for x in resources if 'ILi128ELi32ELi32E' in x['name']);assert b.keys()==c.keys()
ident={k:{'baseline_bytes':len(b[k]),'candidate_bytes':len(c[k]),'exact':b[k]==c[k],'baseline_sha256':hashlib.sha256(b[k]).hexdigest(),'candidate_sha256':hashlib.sha256(c[k]).hexdigest()}for k in b if k!=big};different=[k for k,v in ident.items()if not v['exact']]
cmd([str(lib/'llvm-objdump'),'-d','--mcpu=gfx1151','--disassemble-symbols='+big,str(p/'gfx1151.hsaco')],p/'native-big.s')
relocations=[]
for sym in different:
 pairs=[]
 for f in [baseline,p/'gfx1151.hsaco']:
  text=cmd([str(lib/'llvm-objdump'),'-d','--mcpu=gfx1151','--disassemble-symbols='+sym,str(f)])
  lines=[]
  for line in text.splitlines():
   m=re.match(r'\s*(.*?)\s*// ([0-9A-Fa-f]+):',line)
   if m:lines.append((m[1],int(m[2],16)))
  pairs.append(lines)
 assert len(pairs[0])==len(pairs[1])
 changed=0
 for i,((a,pa),(z,pz))in enumerate(zip(*pairs)):
  if a==z:continue
  ma=re.fullmatch(r's_add_u32 (s\d+), \1, (0x[0-9a-f]+)',a);mz=re.fullmatch(r's_add_u32 (s\d+), \1, (0x[0-9a-f]+)',z)
  assert ma and mz and ma[1]==mz[1],(sym,a,z)
  assert pairs[0][i-1][0].startswith('s_getpc_b64') and pairs[1][i-1][0].startswith('s_getpc_b64')
  assert (pa+int(ma[2],16))%(1<<32)==(pz+int(mz[2],16))%(1<<32),(a,z)
  changed+=1
 relocations.append({'symbol':sym,'changed_PC_relative_adds_only':changed,'resolved_targets_equal':True})
result={'resources':resources,'target_big':big,'non_BIG_function_count':len(ident),'non_BIG_byte_differences':different,'non_BIG_identity':ident,'non_BIG_relocation_checks':relocations,'scope':'Function byte identities include codeobject-relative constant references; any difference requires relocation-aware inspection, not automatic semantic equivalence.'};(p/'gate.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k]for k in ['resources','non_BIG_function_count','non_BIG_byte_differences']},indent=2));assert all(x['private_segment_fixed_size']==x['vgpr_spill_count']==0 for x in resources)
