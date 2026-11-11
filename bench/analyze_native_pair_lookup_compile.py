#!/usr/bin/env python3
"""Offline production-baseline identity/resources and native pair-lookup ISA gate."""
import argparse,collections,hashlib,json,pathlib,re
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('artifact',type=pathlib.Path);a=ap.parse_args();p=a.artifact.resolve();bank=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.s';texts={k:(p/(k+'-hip-amdgcn-amd-amdhsa-gfx1151.s')).read_text() for k in ['baseline','candidate']};texts['production']=bank.read_text()
def functions(s):
 out={}
 for m in re.finditer(r'(?m)^(_ZN\S*ds41_bulk_native_(?:gate_up|project)\S*):',s):
  b=s[m.end():];b=b[:b.index('.Lfunc_end')];ops=[]
  for line in b.splitlines():
   line=line.split(';')[0].strip()
   if re.match(r'^(s_|v_|ds_|flat_|global_|buffer_|scratch_)',line):ops.append(re.sub(r'\.LBB\d+_', '.LBB_',re.sub(r'\s+',' ',line)))
  out[m[1]]=ops
 return out
fun={k:functions(v) for k,v in texts.items()};records=[]
for name,b in fun['baseline'].items():
 c=fun['candidate'][name];old=fun['production'][name]
 # PC-relative .rodata labels need separate object identity proof; retain them
 # rather than waiving arbitrary mismatches in this source-level identity gate.
 diffs=[{'index':i,'baseline':x,'production':y} for i,(x,y) in enumerate(zip(b,old)) if x!=y]
 resources={}
 for arm in ['baseline','candidate']:
  s=texts[arm];m=re.search(r'\.name:\s+'+re.escape(name)+r'\s',s);assert m
  block=s[max(0,s.rfind('  - .args:',0,m.start())):];block=block[:block.find('  - .args:',15)] if '  - .args:'in block[15:] else block
  resources[arm]={key:int(re.search(r'\.'+key+r':\s+(\d+)',block)[1]) for key in ['vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size']}
 def census(ops):
  z=collections.Counter(o.split()[0] for o in ops)
  return {'total_entries':len(ops),'VALU':sum(n for op,n in z.items() if op.startswith('v_')),'WMMA':sum(n for op,n in z.items() if 'wmma'in op),'entries_containing_mul_f32':sum('mul_f32' in o for o in ops),'BF16_RNE_add3':sum('v_add3_u32'in o and '0x7fff'in o for o in ops),'scratch':sum(n for op,n in z.items() if op.startswith('scratch_')),'VMEM_load':sum(n for op,n in z.items() if op.startswith(('global_load','flat_load','buffer_load'))),'LDS_store':sum(n for op,n in z.items() if op.startswith('ds_store'))}
 records.append({'name':name,'baseline_production_instruction_exact':b==old,'baseline_entries':len(b),'production_entries':len(old),'first_differences':diffs[:8],'resources':resources,'census':{'baseline':census(b),'candidate':census(c)},'static_instruction_ratio':len(b)/len(c)})
assert len(records)==4
out={'source_SHA256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in texts.items()},'records':records,'scope':'whole-function static instructions, including prologue/epilogue/masks; not dynamic paths, cycle counts, achieved occupancy or speedup','production_baseline_gate_PASS':all(x['baseline_production_instruction_exact'] for x in records),'zero_private_scratch_gate_PASS':all(x['resources']['candidate']['private_segment_fixed_size']==0 and x['census']['candidate']['scratch']==0 for x in records)}
(p/'compile-analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
