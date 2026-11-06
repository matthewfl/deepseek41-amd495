#!/usr/bin/env python3
"""Read-only exact-production global-raw code gate."""
from pathlib import Path
import json,re,hashlib,collections,sys
p=Path(sys.argv[1]);old=Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1'
def funcs(path):
 s=path.read_text();out={}
 for m in re.finditer(r'\.type\s+(\S+),@function',s):
  n=m[1];end=s.index('\n\t.size\t'+n+',',m.end());ops=[]
  for x in s[m.end():end].splitlines():
   x=x.split(';')[0].strip()
   if not x or x.startswith('.') or x.endswith(':'):continue
   x=re.sub(r'\.LBB\d+_','.LBB_',x);x=re.sub(r'\.LCPI\d+_','.LCPI_',x);ops.append(x)
  out[n]=ops
 return out
a=funcs(old/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.s');b=funcs(p/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.s');assert a.keys()<=b.keys();assert all(a[n]==b[n] for n in a)
bn=next(n for n in b if 'mmb_iq2_selector_routed_glu_kernelILi128' in n);cn=next(n for n in b if 'mmb_global_raw_routed_glu_kernelILi128' in n);wm=lambda x:[i for i in x if i.startswith('v_wmma')];assert wm(b[bn])==wm(b[cn]) and len(wm(b[cn]))==16
notes=(p/'metadata.txt').read_text();resources={};args={}
for label,n in [('baseline',bn),('candidate',cn)]:
 end=notes.index('    .name:           '+n);begin=notes.rfind('  - .args:',0,end);after=notes[end:];after=after[:after.index('  - .args:')] if '  - .args:' in after else after
 r={k:int(re.search(r'\.'+k+r':\s*(\d+)',after)[1]) for k in ['vgpr_count','sgpr_count','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','wavefront_size','workgroup_processor_mode']};r['LDS']=int(re.findall(r'\.group_segment_fixed_size:\s*(\d+)',notes[begin:end])[-1]);assert r['vgpr_count']==253 and r['LDS']==55296 and r['private_segment_fixed_size']==r['vgpr_spill_count']==r['sgpr_spill_count']==0;resources[label]=r
 # Preserve explicit argument offsets/sizes (hidden ABI args also retained).
 block=notes[begin:end];args[label]=[(int(x),int(y)) for x,y in re.findall(r'\.offset:\s*(\d+)\s*\n\s*\.size:\s*(\d+)',block)]
assert args['baseline']==args['candidate'];ca=collections.Counter(x.split()[0] for x in b[bn]);cb=collections.Counter(x.split()[0] for x in b[cn]);assert ca['flat_load_b64']==16 and ca['flat_load_d16_b16']==ca['flat_load_d16_hi_b16']==8;assert not any(k.startswith('flat_') for k in cb);assert cb['global_load_b64']==16 and cb['global_load_d16_b16']==cb['global_load_d16_hi_b16']==8;assert ca['s_barrier']==cb['s_barrier']==35 and ca['buffer_gl0_inv']==cb['buffer_gl0_inv']==27
report={'status':'PASS compile/resource/source identity; NO GPU','unchanged_existing_functions':len(a),'baseline_name':bn,'candidate_name':cn,'resources':resources,'exact16_WMMA_register_operand_order':True,'same_kernel_argument_offset_sizes':args['baseline'],'static_opcode_delta':{k:cb[k]-ca[k] for k in sorted(ca.keys()|cb.keys()) if ca[k]!=cb[k]},'baseline_flat_loads':{'b64':16,'d16_b16':8,'d16_hi_b16':8},'candidate_FLAT':0,'candidate_global_raw_loads':{'b64':16,'d16_b16':8,'d16_hi_b16':8},'barriers':35,'baseline_gl0_inv':ca['buffer_gl0_inv'],'candidate_gl0_inv':cb['buffer_gl0_inv'],'caveat':'GLOBAL reads remove raw G/U FLAT instruction counter participation; current trace producer links do not establish prior FLAT interference, and data-dependent VMEM waits/barriers remain. No performance claim.','hashes':{f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ['mmb.cu','helper.cuh','wrapper.cuh','mmb-hip-amdgcn-amd-amdhsa-gfx1151.out','libggml-hip.so.0','baseline.s','candidate.s','metadata.txt']}};(p/'compile-gate.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
