#!/usr/bin/env python3
"""Owner-only comparison; serial numerical failures remain failed exit codes."""
import argparse, hashlib, json, os, pathlib, re, subprocess, sys
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out=a.output.resolve()
root=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'tools'))
from amd495_defaults import EXECUTOR_DEFAULTS
results=[]
for name,members,rows,hot in [('two-causal',2,512,0),('three-engram',3,512,0),('four-mixed',4,2048,3)]:
 base={k:v for k,v in os.environ.items() if not k.startswith(('LUCE_','GGML_','DS41_','LD_PRELOAD'))};base.update(EXECUTOR_DEFAULTS)
 base.update(DS41_COHORT_FIXTURE='1',DS41_COHORT_MEMBERS=str(members),DS41_COHORT_ROWS=str(rows),DS41_COHORT_SHARED_MXFP8='1',DS41_COHORT_OWNER_COMPARE='1',LUCE_DS4_PREFILL_ARENA_CHUNK_MB='0',LUCE_DS41_PREFILL_SHARED_ARENA='1',LUCE_DS41_MONOLITHIC_PREFILL_FLASH='1',LUCE_DS41_CAUSAL_DECODER_TAIL='1' if members==2 else '0')
 if members==2:base['DS41_COHORT_CONE']='1'
 if members==3:base.update(DS41_COHORT_ENGRAM='1',LUCE_DS4_ENGRAM_DEVICE='1')
 pairs=[]
 for mode in ['per_member','generation']:
  stem=f'{name}-{mode}-complete';env=dict(base,DS41_METADATA_OWNER_TEST_MODE=mode,DS41_COHORT_STATE_DUMP=str(out/(stem+'.bin')))
  (out/(stem+'-environment.json')).write_text(json.dumps({k:v for k,v in env.items() if k.startswith(('LUCE_','GGML_','DS41_','OMP_'))},indent=2)+'\n')
  with (out/(stem+'.log')).open('w') as log:
   r=subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'fixture'),'2',str(hot)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=150)
  text=(out/(stem+'.log')).read_text();assert r.returncode==1 and 'OWNER_COMPARE complete numerical_failures' in text and 'exited with code 01' in text and 'Program received signal' not in text,(stem,r.returncode)
  data=(out/(stem+'.bin')).read_bytes();item=dict(case=name,mode=mode,exit=r.returncode,serial_quality='FAILED; unchanged thresholds',complete_lifecycle=True,state_bytes=len(data),sha256=hashlib.sha256(data).hexdigest());pairs.append(item);print(json.dumps(item),flush=True)
 assert pairs[0]['sha256']==pairs[1]['sha256'];results.extend(pairs)
 if members==4:
  maps=[]
  for mode in ['per_member','generation']:
   env=dict(base,DS41_METADATA_OWNER_TEST_MODE=mode,LD_PRELOAD=str(out/'count_mappings.so'))
   with (out/(mode+'-complete-mapping.log')).open('w') as log:r=subprocess.run([str(out/'fixture'),'2',str(hot)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=150)
   text=(out/(mode+'-complete-mapping.log')).read_text();assert r.returncode==1 and 'OWNER_COMPARE complete numerical_failures' in text
   points={}
   for line in text.splitlines():
    if line.startswith('METADATA_MAPPING '):
     row=dict(re.findall(r'(\w+)=([^ ]+)',line))
     if int(row['bytes'])==112<<20:points[row['label']]={k:int(v) for k,v in row.items() if k not in ['label','bytes']}
   assert points['process_exit']['live']==0
   maps.append(dict(mode=mode,checkpoints=points))
  assert maps[0]['checkpoints']['process_exit']['mmap']>maps[1]['checkpoints']['process_exit']['mmap']
  for before,after in [('serial_references_retired','normal_cohort_retired'),('normal_cohort_retired','cancelled_cohort_retired')]:
   x=maps[1]['checkpoints'][before];y=maps[1]['checkpoints'][after]
   assert all(y[k]-x[k]==1 for k in ['mmap','mlock','munmap']) and y['live']==0
  results.append(dict(case='direct-mapping',measurements=maps))
 (out/'complete-owner-results.json').write_text(json.dumps(dict(scope='owner-only equivalence; serial numerical qualification FAILED',fixture_sha256=hashlib.sha256((out/'fixture').read_bytes()).hexdigest(),results=results),indent=2)+'\n')
print('OWNER_ONLY equivalence and lifetime PASS; serial numerical qualification remains FAILED',flush=True)
