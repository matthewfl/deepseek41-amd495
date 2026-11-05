#!/usr/bin/env python3
"""Prepare private one-TU metadata-reuse qualification; --run requires the GPU lease."""
import argparse, hashlib, json, os, pathlib, re, shlex, shutil, signal, subprocess, sys
P=pathlib.Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=P,required=True);p.add_argument('--output',type=P,required=True);p.add_argument('--run',action='store_true');p.add_argument('--reuse-common',action='store_true');p.add_argument('--reuse-build',action='store_true');p.add_argument('--skip-singleton',action='store_true');p.add_argument('--build-only',action='store_true');p.add_argument('--mxfp8',action='store_true');a=p.parse_args()
root=P(__file__).resolve().parents[2];build=a.build.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'tools'))
from amd495_defaults import EXECUTOR_DEFAULTS
mainroot=P(json.loads((build/'compile_commands.json').read_text())[0]['directory'])
commands=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-gpu-stager_executor'],text=True).splitlines()
fixture_line=next(c for c in commands if c.endswith('/check_stager_executor.cpp') and ' -c ' in c)
mainroot=P(shlex.split(fixture_line)[-1]).parents[3]
common_commands=subprocess.check_output(['ninja','-C',str(build),'-t','commands','luce_common'],text=True).splitlines()
stager_line=next(c for c in common_commands if c.endswith('/adaptive_prefill_stager.cpp') and ' -c ' in c)
def compile_command(line,name):
 command=shlex.split(line)
 for flag in ['-MT','-MF']:
  if flag in command:i=command.index(flag);del command[i:i+2]
 if '-MD' in command:command.remove('-MD')
 command=[x.replace(str(mainroot),str(root)) if x.startswith('-I') or x.endswith('.cpp') else x for x in command]
 command[command.index('-o')+1]=str(out/name)
 return command
fixture_obj=out/'check_stager_executor.cpp.o';stager_obj=out/'adaptive_prefill_stager.cpp.o'
fixture_compile=compile_command(fixture_line,fixture_obj.name);stager_compile=compile_command(stager_line,stager_obj.name)
line=commands[-1];assert line.startswith(': && ') and line.endswith(' && :')
link=shlex.split(line[5:-5]);old_fixture=next(x for x in link if x.endswith('/check_stager_executor.cpp.o'))
archive=out/'libluce_common.a';link[link.index(old_fixture)]=str(fixture_obj);link[link.index('runtime/libluce_common.a')]=str(archive);link[link.index('-o')+1]=str(out/'fixture')
# Remove generated dependency outputs from private commands.
link=[x for x in link if not x.startswith('-Wl,--dependency-file=')]
plan={'source_root':str(root),'source_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'main_root':str(mainroot),'build':str(build),'fixture_compile':fixture_compile,'stager_compile':stager_compile,'link':link,'cases':['1 mixed2048','2 causal512','3 Engram512','4 mixed2048'],'scope':'private archive replacement and fixture; no installed library mutation'}
plan['codec_variant']='MXFP8' if a.mxfp8 else 'Q8_0'
plan['baseline_owner']='private fixture per_member metadata control'
plan['skip_singleton']=a.skip_singleton
plan['source_hashes']={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['runtime/src/deepseek4/deepseek4_graph.cpp','runtime/src/deepseek4/adaptive_prefill_stager.cpp','tests/runtime/prefill/cohort_stager_fixture.h','tests/runtime/prefill/check_stager_executor.cpp','tests/runtime/prefill/cohort_shared_codec_fixture.h','bench/metadata_reuse/count_mappings.c']}
plan['executor_defaults']=EXECUTOR_DEFAULTS
plan['executor_defaults_source_sha256']=hashlib.sha256((root/'tools/amd495_defaults.py').read_bytes()).hexdigest()
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if not (a.run or a.build_only):print('Prepared only:',out/'plan.json');raise SystemExit
(out/'results.json').write_text(json.dumps({'status':'RUNNING; no qualification claim'},indent=2)+'\n')

def bounded(cmd,log,timeout=150,**kw):
 with (out/log).open('w') as f,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,**kw) as process:
  try:status=process.wait(timeout=timeout)
  except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait();raise
  if status:
   (out/'results.json').write_text(json.dumps({'status':'FAILED','log':log,'exit':status},indent=2)+'\n')
  assert status==0,(log,status)

def sha(path):
 h=hashlib.sha256()
 with P(path).open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()
if not a.reuse_build:
 if not a.reuse_common:
  shutil.copy2(build/'runtime/libluce_common.a',archive)
  bounded(stager_compile,'stager-compile.log',cwd=build)
  bounded(['ar','r',str(archive),str(stager_obj)],'archive.log',cwd=out)
 bounded(fixture_compile,'fixture-compile.log',cwd=build)
 bounded(link,'link.log',cwd=build)
 bounded(['/usr/bin/cc','-O2','-std=gnu11','-shared','-fPIC',str(root/'bench/metadata_reuse/count_mappings.c'),'-o',str(out/'count_mappings.so')],'preload-compile.log')
if a.build_only:
 (out/'results.json').write_text(json.dumps({'status':'BUILT_NOT_RUN; no GPU execution'},indent=2)+'\n')
 print('Private build complete; no GPU execution');raise SystemExit
bounded([str(build/'ds41-reusable-graph-metadata')],'cpu-reusable-metadata.log',timeout=20)
results=[]
for name,members,rows,hot,extra in [('singleton-mixed',1,2048,3,{}),('two-causal',2,512,0,{'DS41_COHORT_CONE':'1','LUCE_DS41_MONOLITHIC_PREFILL_FLASH':'1'}),('three-engram',3,512,0,{'DS41_COHORT_ENGRAM':'1','LUCE_DS4_ENGRAM_DEVICE':'1'}),('four-mixed',4,2048,3,{})]:
 if a.skip_singleton and members==1:continue
 env={k:v for k,v in os.environ.items() if not k.startswith(('LUCE_','GGML_'))}
 env.update(EXECUTOR_DEFAULTS)
 env['DS41_METADATA_OWNER_TEST_MODE']='generation'
 if a.mxfp8:env['DS41_COHORT_SHARED_MXFP8']='1'
 else:env.pop('DS41_COHORT_SHARED_MXFP8',None)
 # The two-layer synthetic model has no decoder-only layers after its last
 # KV source. The separate four-layer cone case enables the real cone path.
 env['LUCE_DS41_CAUSAL_DECODER_TAIL']='1' if name=='two-causal' else '0'
 for flag in ['DS41_COHORT_CONE','DS41_COHORT_ENGRAM']:env.pop(flag,None)
 env.update(DS41_COHORT_FIXTURE='1',DS41_COHORT_MEMBERS=str(members),DS41_COHORT_ROWS=str(rows),LUCE_DS4_PREFILL_ARENA_CHUNK_MB='0',LUCE_DS41_PREFILL_SHARED_ARENA='1',LUCE_DS41_MONOLITHIC_PREFILL_FLASH='1');env.update(extra)
 (out/(name+'-environment.json')).write_text(json.dumps({k:v for k,v in sorted(env.items()) if k.startswith(('LUCE_','GGML_','DS41_','OMP_'))},indent=2)+'\n')
 bounded(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'fixture'),'2',str(hot)],name+'.log',env=env)
 text=(out/(name+'.log')).read_text();assert 'exited normally' in text and 'Program received signal' not in text and f'PASS actual coordinator {members} initial distinct requests' in text
 metrics=re.findall(r'COHORT state\d+ exact(\d+)',text);assert metrics and all(x=='1' for x in metrics),'Numerical state differs'
 results.append({'case':name,'members':members,'rows':rows,'normal_exit':True,'all_state_and_feature_comparisons_exact':True})
 if members==4:
  for label,binary in [('baseline',out/'fixture'),('candidate',out/'fixture')]:
   probe_env=dict(env,LD_PRELOAD=str(out/'count_mappings.so'))
   probe_env['DS41_METADATA_OWNER_TEST_MODE']='per_member' if label=='baseline' else 'generation'
   probe_env['DS41_COHORT_STATE_DUMP']=str(out/(label+'-state.bin'))
   bounded([str(binary),'2',str(hot)],label+'-mapping.log',env=probe_env)
   text=(out/(label+'-mapping.log')).read_text();assert 'PASS actual coordinator 4 initial distinct requests' in text
   checkpoints={}
   for row in text.splitlines():
    if row.startswith('METADATA_MAPPING '):
     item=dict(re.findall(r'(\w+)=([^ ]+)',row));checkpoints[(item['label'],int(item['bytes']))]={k:int(v) for k,v in item.items() if k not in ['label','bytes']}
   assert checkpoints[('process_exit',112<<20)]['live']==0,'112MiB owner leaked'
   results.append({'case':label+'-mapping','checkpoints':{f'{k[0]}:{k[1]}':v for k,v in checkpoints.items()}})
  with (out/'baseline-state.bin').open('rb') as x,(out/'candidate-state.bin').open('rb') as y:
   while True:
    block=x.read(8<<20);assert block==y.read(8<<20),'Baseline/candidate full graph state mismatch'
    if not block:break
  results.append({'case':'metadata-owner-state-comparison','bitexact':True,'state_bytes':(out/'baseline-state.bin').stat().st_size})
  candidate=results[-2]['checkpoints'];baseline=results[-3]['checkpoints']
  for first,last in [('serial_references_retired','normal_cohort_retired'),('normal_cohort_retired','cancelled_cohort_retired')]:
   before=candidate[f'{first}:{112<<20}'];after=candidate[f'{last}:{112<<20}']
   assert after['mmap']-before['mmap']==1 and after['mlock']-before['mlock']==1
   assert after['munmap']-before['munmap']==1 and after['live']==0
  assert baseline[f'process_exit:{112<<20}']['mmap']>candidate[f'process_exit:{112<<20}']['mmap'],'No mapping churn reduction'
(out/'results.json').write_text(json.dumps({'results':results,'fixture_sha256':sha(out/'fixture'),'baseline_fixture_sha256':sha(out/'fixture'),'private_common_sha256':sha(archive)},indent=2)+'\n')
print(json.dumps(results,indent=2))
