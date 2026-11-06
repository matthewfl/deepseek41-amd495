#!/usr/bin/env python3
"""Offline fixed prototype source/resource/ISA gate; no GPU."""
from pathlib import Path
import re,json,hashlib,collections,sys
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
a=funcs(old/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.s');b=funcs(p/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.s');assert a.keys()<=b.keys() and all(a[n]==b[n] for n in a);n=next(n for n in b if 'mmb_wtm16_regpipe_routed_glu_kernel' in n);notes=(p/'metadata.txt').read_text();at=notes.index('    .name:           '+n);before=notes[notes.rfind('  - .args:',0,at):at];after=notes[at:];after=after[:after.index('  - .args:')] if '  - .args:' in after else after
r={k:int(re.search(r'\.'+k+r':\s*(\d+)',after)[1]) for k in ['vgpr_count','sgpr_count','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','wavefront_size','workgroup_processor_mode']};r['LDS']=int(re.search(r'\.group_segment_fixed_size:\s*(\d+)',before)[1]);r['max_flat_workgroup_size']=int(re.search(r'\.max_flat_workgroup_size:\s*(\d+)',before)[1]);assert r['vgpr_count']==191 and r['LDS']==55296 and r['max_flat_workgroup_size']==512 and r['private_segment_fixed_size']==r['vgpr_spill_count']==r['sgpr_spill_count']==0;c=collections.Counter(x.split()[0] for x in b[n]);assert c['v_wmma_f32_16x16x16_bf16']==32 and not any(k.startswith('scratch_') for k in c)
# Pin optimized static schedule scopes. These exact basic-block identities are artifact-specific.
s=(p/'candidate.s').read_text();blocks={};parts=re.split(r'^(\.LBB\d+_\d+):[^\n]*\n',s,flags=re.M)
for i in range(1,len(parts),2):blocks[parts[i]]=parts[i+1]
B=lambda i:blocks['.LBB25_'+str(i)]
assert sum(B(i).count('v_wmma') for i in [104,105,106,107])==8
assert B(108).count('global_load_b128')==4
assert sum(B(i).count('v_wmma') for i in [112,113,114,115])==8
assert B(116).count('v_perm_b32')==8 and B(116).count('global_load_b128')==4
assert sum(B(i).count('v_wmma') for i in [120,121,122,123])==8
assert B(124).count('v_perm_b32')==8
assert sum(B(i).count('v_wmma') for i in [128,129,130,84])==8
assert 'vmcnt' not in ''.join(B(i) for i in [112,113,114,115,120,121,122,123])
assert B(85).index('s_barrier')<B(85).index('ds_store_b128') and B(85).count('ds_store_b128')==6
report={'status':'PASS static resource/interleave/source gate; NO GPU','unchanged_existing_functions':len(a),'candidate_name':n,'baseline_name':next(n for n in b if 'mmb_iq2_selector_routed_glu_kernelILi128' in n),'resource':r,'physical_and_encoded_VGPR':192,'compiler_occupancy':8,'necessary_WGs_per_WGP':2,'actual_residency_unmeasured':True,'static_WMMA':32,'expected_dynamic_WMMA_per_wave':2560,'expected_dynamic_WMMA_per_CTA':40960,'phase_blocks':{'raw_prefetch':['87','93'],'K0':['104','105','106','107'],'first_lookup':'108','K16':['112','113','114','115'],'first_finish_second_lookup':'116','K32':['120','121','122','123'],'second_finish':'124','K48':['128','129','130','84'],'retire_then_publish':'85'},'phase_caveat':'artifact-specific optimized CFG plus source closure, not executed timeline; raw FLAT can still share LGKM drains; GLOBAL codebook loads have no explicit VMEM drain across intervening matrix groups','total_fragment_LDS_requested_bytes_ratio':1.5,'stage_barriers_dynamic':161,'epilogue_barriers_dynamic':8,'opcode_counts':dict(c),'hashes':{f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ['mmb.cu','helper.cuh','wrapper.cuh','cpu-proof.json','mmb-hip-amdgcn-amd-amdhsa-gfx1151.out','candidate.s','metadata.txt','libggml-hip.so.0','phase-op-excerpt.txt']}};(p/'compile-gate.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['opcode_counts','hashes']},indent=2))
