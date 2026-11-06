#!/usr/bin/env python3
"""Read-only complete-FFN code/resource/private-link gate, no GPU."""
import pathlib,re,json,subprocess,hashlib,os,sys
p=pathlib.Path(sys.argv[1]);old=pathlib.Path.home()/'.cache/ds41-runs/selector-codebook-ffn-v1';sha=lambda b:hashlib.sha256(b).hexdigest()
def functions(path):
 s=path.read_text();result={}
 for m in re.finditer(r'^\s*\.type\s+(\S+),@function\s*$',s,re.M):
  name=m[1];e=s.index('\n\t.size\t'+name+',',m.end());body=s[m.end():e];ops=[]
  for line in body.splitlines():
   line=line.split(';')[0].strip()
   if not line or line.startswith('.') or line.endswith(':') or line.startswith(name+':'):continue
   line=re.sub(r'\.LBB\d+_', '.LBB_',line);line=re.sub(r'\.LCPI\d+_', '.LCPI_',line);line=re.sub(r'\.Lfunc_(begin|end)\d+',r'.Lfunc_\1',line);ops.append(line)
  result[name]=ops
 return result
oldf=functions(old/'mmb-selector-hip-amdgcn-amd-amdhsa-gfx1151.s');newf=functions(p/'mmb-selector-hip-amdgcn-amd-amdhsa-gfx1151.s');assert oldf.keys()==newf.keys();changed=[n for n in oldf if oldf[n]!=newf[n]];assert len(changed)==1 and 'mmb_selector_routed_glu_kernel' in changed[0];same=[{'name':n,'normalized_equal':True,'instructions':len(newf[n]),'sha256':sha('\n'.join(newf[n]).encode())} for n in oldf if n not in changed];prior_required=json.loads((old/'unchanged-kernel-gate.json').read_text())['functions'];assert len(prior_required)==141;assert all(oldf[x['name']]==newf[x['name']] for x in prior_required)
llvm=pathlib.Path('/opt/rocm/lib/llvm/bin');elf=p/'mmb-selector-hip-amdgcn-amd-amdhsa-gfx1151.out';notes=subprocess.check_output([str(llvm/'llvm-readobj'),'--notes',str(elf)],text=True);(p/'metadata.txt').write_text(notes);resources=[]
for name in [changed[0],next(n for n in oldf if 'mmb_routed_glu_kernelILi128ELi128ELi32ELi64ELi48' in n)]:
 at=notes.index('    .name:           '+name);block=notes[at:];block=block[:block.index('  - .args:')] if '  - .args:' in block else block;r={k:int(re.search(r'\.'+k+r':\s*(\d+)',block)[1]) for k in ['vgpr_count','sgpr_count','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','wavefront_size','workgroup_processor_mode']};r['LDS']=int(re.findall(r'\.group_segment_fixed_size:\s*(\d+)',notes[:at])[-1]);r['name']=name;assert r['vgpr_count']==253 and r['private_segment_fixed_size']==r['vgpr_spill_count']==r['sgpr_spill_count']==0 and r['LDS']==55296;resources.append(r)
assert [x for x in oldf[changed[0]] if 'v_wmma_' in x]==[x for x in newf[changed[0]] if 'v_wmma_' in x]
nm=subprocess.check_output(['nm','-D',str(p/'runtime/libggml-hip.so.0')],text=True);exports=[x for x in nm.splitlines() if 'ds41_selector_ffn_' in x];assert len(exports)==2
ldd=subprocess.check_output(['ldd',str(p/'check-selector-ffn')],text=True,env=dict(os.environ,LD_LIBRARY_PATH=str(p/'runtime')+':/opt/rocm/lib'));ggml=[x.strip() for x in ldd.splitlines() if 'libggml' in x];assert len(ggml)==4 and all(str(p/'runtime') in x for x in ggml)
plan=json.loads((p/'plan.json').read_text());pins={str(p/n):sha((p/n).read_bytes()) for n in [*plan['generated_hashes'],'check-selector-ffn','runtime/libggml.so.0','runtime/libggml-base.so.0','runtime/libggml-cpu.so.0','runtime/libggml-hip.so.0','mmb-selector-hip-amdgcn-amd-amdhsa-gfx1151.out']};report={'status':'PASS compile-only; NO GPU','changed_function':changed,'unchanged_functions':same,'original_required_141_all_equal':True,'resources':resources,'exact_candidate_WMMA_vector_order_vs_global':True,'exports':exports,'private_GGML_resolution':ggml,'pins':pins,'host_data_gate':'20 increasingF16basehalfs/row blockvariation compiledbutunexecuted; alloldowners/journals/refund/capturelimits maintained'};(p/'compile-gate.json').write_text(json.dumps(report,indent=2)+'\n');print('PASS',len(same),'unchanged functions;',resources,flush=True)
