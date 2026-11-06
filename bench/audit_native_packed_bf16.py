#!/usr/bin/env python3
import pathlib,subprocess,json,re,hashlib,collections
from elftools.elf.elffile import ELFFile
p=pathlib.Path.home()/'.cache/ds41-runs/native-packed-bf16-compile-v1';b=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.out';llvm=pathlib.Path('/opt/rocm/lib/llvm/bin')
def run(args):return subprocess.check_output(list(map(str,args)),text=True)
subprocess.run(['objcopy','--dump-section','.hip_fatbin='+str(p/'fatbin'),str(p/'candidate.o')],check=True)
subprocess.run([str(llvm/'clang-offload-bundler'),'-unbundle','-type=o','-targets=hipv4-amdgcn-amd-amdhsa--gfx1151','-input='+str(p/'fatbin'),'-output='+str(p/'candidate.hsaco')],check=True)
def functions(f):
 with f.open('rb')as h:
  e=ELFFile(h);d={}
  for s in e.get_section_by_name('.symtab').iter_symbols():
   if s['st_info']['type']=='STT_FUNC' and s['st_size']:
    sec=e.get_section(s['st_shndx']);off=s['st_value']-sec['sh_addr'];d[s.name]=sec.data()[off:off+s['st_size']]
  return d
base=functions(b);cand=functions(p/'candidate.hsaco');assert base.keys()==cand.keys()
notes={};isa={};resources={}
for arm,f in [('baseline',b),('candidate',p/'candidate.hsaco')]:
 n=run([llvm/'llvm-readobj','--notes',f]);(p/(arm+'-metadata.txt')).write_text(n);notes[arm]=n
 dis=run([llvm/'llvm-objdump','-d','--mcpu=gfx1151',f]);(p/(arm+'-isa.txt')).write_text(dis);isa[arm]=dis
 resources[arm]=[]
 for block in n.split('  - .args:'):
  m=re.search(r'\.name:\s+(\S*ds41_bulk_native_(?:gate_up|project)\S*)',block)
  if m:
   r={'name':m[1]}
   for key in ['vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count']:
    q=re.search(r'\.'+key+r':\s+(\d+)',block);r[key]=int(q[1]) if q else None
   resources[arm].append(r)
differences=[{'name':k,'baseline_bytes':len(base[k]),'candidate_bytes':len(cand[k]),'native':('ds41_bulk_native_'in k)}for k in base if base[k]!=cand[k]]
r={'baseline_module':str(b),'baseline_sha256':hashlib.sha256(b.read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256((p/'candidate.hsaco').read_bytes()).hexdigest(),'function_count':len(base),'raw_identical_functions':sum(base[k]==cand[k]for k in base),'differences':differences,'resources':resources,'scope':'raw body differences include PC-relative constant relocations; not normalized as equivalent without proof'}
(p/'audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
