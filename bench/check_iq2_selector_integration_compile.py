#!/usr/bin/env python3
"""Offline integrated production code gate; no GPU execution."""
from pathlib import Path
import re,json,hashlib,subprocess,sys
p=Path(sys.argv[1]);baseline=Path.home()/'.cache/ds41-runs/selector-codebook-ffn-v1';qualified=Path.home()/'.cache/ds41-runs/selector-cachedscale-ffn-v1';llvm=Path('/opt/rocm/lib/llvm/bin');elf=p/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.out';sha=lambda b:hashlib.sha256(b).hexdigest()
def functions(path):
 s=path.read_text();result={}
 for m in re.finditer(r'^\s*\.type\s+(\S+),@function\s*$',s,re.M):
  n=m[1];end=s.index('\n\t.size\t'+n+',',m.end());ops=[]
  for line in s[m.end():end].splitlines():
   line=line.split(';')[0].strip()
   if not line or line.startswith('.') or line.endswith(':') or line.startswith(n+':'):continue
   line=re.sub(r'\.LBB\d+_', '.LBB_',line);line=re.sub(r'\.LCPI\d+_', '.LCPI_',line);line=re.sub(r'\.Lfunc_(begin|end)\d+',r'.Lfunc_\1',line);ops.append(line)
  result[n]=ops
 return result
old=functions(baseline/'mmb-selector-hip-amdgcn-amd-amdhsa-gfx1151.s');new=functions(p/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.s');q=functions(qualified/'mmb-selector-hip-amdgcn-amd-amdhsa-gfx1151.s');common=old.keys()&new.keys();assert len(common)==258;assert all(old[n]==new[n] for n in common);required=json.loads((baseline/'unchanged-kernel-gate.json').read_text())['functions'];assert len(required)==141 and all(x['name'] in common for x in required)
name=next(n for n in new if 'mmb_iq2_selector_routed_glu_kernel' in n);qn=next(n for n in q if 'mmb_selector_routed_glu_kernel' in n);wm=[x for x in new[name] if 'v_wmma' in x];assert len(wm)==16 and wm==[x for x in q[qn] if 'v_wmma' in x]
def normalize_table_symbols(ops):
 return [line.replace('_ZN12_GLOBAL__N_117iq2_selector_gridE','IQ2_SELECTOR_GRID').replace('_ZL17iq2_selector_grid','IQ2_SELECTOR_GRID').replace('_ZN12_GLOBAL__N_117iq2_selector_signE','IQ2_SELECTOR_SIGN').replace('_ZL17iq2_selector_sign','IQ2_SELECTOR_SIGN') for line in ops]
assert normalize_table_symbols(new[name])==normalize_table_symbols(q[qn])
notes=subprocess.check_output([str(llvm/'llvm-readobj'),'--notes',str(elf)],text=True);(p/'metadata.txt').write_text(notes);at=notes.index('    .name:           '+name);block=notes[at:];block=block[:block.index('  - .args:')] if '  - .args:' in block else block;r={k:int(re.search(r'\.'+k+r':\s*(\d+)',block)[1]) for k in ['vgpr_count','sgpr_count','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','wavefront_size','workgroup_processor_mode']};r['LDS']=int(re.findall(r'\.group_segment_fixed_size:\s*(\d+)',notes[:at])[-1]);assert r['vgpr_count']==253 and r['private_segment_fixed_size']==r['vgpr_spill_count']==r['sgpr_spill_count']==0 and r['LDS']==55296
ops=new[name];assert any('iq2_selector_grid' in x for x in ops) and any('iq2_selector_sign' in x for x in ops);assert sum(x.startswith('v_perm_b32') for x in ops)>=32
nm=subprocess.check_output([str(llvm/'llvm-nm'),'--print-size',str(elf)],text=True);tables=[x for x in nm.splitlines() if 'iq2_selector_gridE' in x or 'iq2_selector_signE' in x];assert len(tables)==2 and all(' r ' in x for x in tables);assert sorted(int(x.split()[1],16) for x in tables)==[2048,4096]
exports=subprocess.check_output(['nm','-D',str(p/'libggml-hip.so.0')],text=True);assert 'ggml_backend_cuda_init' in exports
report={'status':'PASS isolated productionTU compile/link; NO GPU','unchanged_common_functions':len(common),'original_required_141_unchanged':True,'candidate_name':name,'resource':r,'exact_WMMA_ops_order_vs_qualified':True,'whole_candidate_ops_equal_qualified':ops==q[qn],'qualified_candidate_equal_after_only_table_symbol_scope_normalization':True,'table_symbol_scope_relocation_differences':sum(x!=y for x,y in zip(ops,q[qn])),'tables_readonly_symbols':tables,'source_grid_and_sign_loadrefs_present':True,'sources':json.loads((p/'plan.json').read_text())['sources'],'deviceobject_sha256':sha(elf.read_bytes()),'private_DSO_sha256':sha((p/'libggml-hip.so.0').read_bytes()),'unchanged_function_hashes':{n:sha('\n'.join(new[n]).encode()) for n in sorted(common)},'tables_lifetime':'static module rodata 6144B outside activation workspace; no runtime alloc/upload'};(p/'compile-gate.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='unchanged_function_hashes'},indent=2))
