#!/usr/bin/env python3
# Offline exact non-native relocation proof; no GPU/build.
import pathlib,json,hashlib,subprocess,re,sys
from elftools.elf.elffile import ELFFile
out=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path.home()/'.cache/ds41-runs/native-direct-bf16-compile-v1'
audit=json.loads((out/'audit.json').read_text());base=pathlib.Path(audit['baseline_module']);candidate=out/'candidate.hsaco'
def funcs(p):
 with p.open('rb')as f:
  e=ELFFile(f);r={}
  for s in e.get_section_by_name('.symtab').iter_symbols():
   if s['st_info']['type']=='STT_FUNC' and s['st_size']and isinstance(s['st_shndx'],int):
    sec=e.get_section(s['st_shndx']);i=s['st_value']-sec['sh_addr'];r[s.name]=sec.data()[i:i+s['st_size']]
  return r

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

x,y=funcs(base),funcs(candidate);bt,ct=objects(base),objects(candidate);records=[]
for d in audit['differences']:
 if d['native']:continue
 n=d['name'];bn,br=normalized(base,n,bt);cn,cr=normalized(candidate,n,ct);assert bn==cn,n
 records.append({'function':n,'baseline':br,'candidate':cr})
r={'pass':True,'functions':len(records),'rule':'Only s_getpc/add/addc immediate resolved to SAME object name, offset, fullobject SHA256; all other instructions identical','baseline_SHA256':hashlib.sha256(base.read_bytes()).hexdigest(),'candidate_SHA256':hashlib.sha256(candidate.read_bytes()).hexdigest(),'records':records}
(out/'non-native-relocations.json').write_text(json.dumps(r,indent=2)+'\n');print('PASS',len(records),'non-native functions')
