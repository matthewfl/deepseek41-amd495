#!/usr/bin/env python3
"""Private SUM/canonical-owner comparison, preserving serial quality failures."""
import argparse,pathlib,os,sys,json,hashlib,subprocess,re
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out=a.output.resolve();root=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'));from amd495_defaults import EXECUTOR_DEFAULTS
results=[]
for name,members,tail,hot in [('one-mixed-tail7',1,7,3),('two-causal-tail8',2,8,0),('three-engram-tail6',3,6,0),('four-mixed-tail6',4,6,3)]:
 pairs=[]
 for canonical in [False,True]:
  stem=name+('-canonical' if canonical else '-sum');env={k:v for k,v in os.environ.items() if not k.startswith(('LUCE_','GGML_','DS41_'))};env.update(EXECUTOR_DEFAULTS)
  env.update(DS41_COHORT_FIXTURE='1',DS41_COHORT_MEMBERS=str(members),DS41_COHORT_ROWS='2048',DS41_COHORT_TAIL=str(tail),DS41_COHORT_OWNER_COMPARE='1',DS41_COHORT_SHARED_MXFP8='1',DS41_COHORT_STATE_DUMP=str(out/(stem+'.bin')),LUCE_DS4_PREFILL_ARENA_CHUNK_MB='128',LUCE_DS41_PREFILL_SHARED_ARENA='1',LUCE_DS41_MONOLITHIC_PREFILL_FLASH='1',LUCE_DS41_CAUSAL_DECODER_TAIL='1' if members==2 else '0')
  if canonical:env['DS41_COHORT_CANONICAL_ARENA']='1'
  if members==2:env['DS41_COHORT_CONE']='1'
  if members==3:env.update(DS41_COHORT_ENGRAM='1',LUCE_DS4_ENGRAM_DEVICE='1')
  (out/(stem+'-environment.json')).write_text(json.dumps({k:v for k,v in env.items() if k.startswith(('LUCE_','GGML_','DS41_','OMP_'))},indent=2)+'\n')
  with (out/(stem+'.log')).open('w') as log:r=subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'fixture'),'2',str(hot)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
  text=(out/(stem+'.log')).read_text();completed='OWNER_COMPARE complete numerical_failures' in text or f'PASS actual coordinator {members} initial' in text
  assert r.returncode in [0,1] and completed and 'Program received signal' not in text,(stem,r.returncode)
  h=hashlib.sha256();n=0
  with (out/(stem+'.bin')).open('rb') as f:
   for block in iter(lambda:f.read(8<<20),b''):n+=len(block);h.update(block)
  item=dict(case=name,canonical=canonical,child_exit=r.returncode,serial_quality='FAILED' if r.returncode else 'PASS',all_lifecycle_journal_checks_completed=True,state_bytes=n,state_sha256=h.hexdigest())
  if canonical:
   assert 'PASS canonical preflight malformed-cap fallback' in text
   m=re.search(r'CANONICAL_PHYSICAL highwater=(\d+) cap=(\d+) tail=(\d+) chunks_guard=1',text);assert m and 0<int(m[1])<=int(m[2]);item.update(highwater=int(m[1]),cap=int(m[2]),tail=int(m[3]))
   preflights=[dict(re.findall(r'(\w+)=([^ ]+)',line)) for line in text.splitlines() if line.startswith('[ds41-prefill-preflight] members=')]
   assert any(x['cache_hit']=='1' and x['selected_rows']=='2048' for x in preflights)
   assert any(x['selected_rows']=='0' for x in preflights)
   item['preflights']=preflights
  pairs.append(item);print(json.dumps(item),flush=True)
 assert pairs[0]['state_sha256']==pairs[1]['state_sha256'] and pairs[0]['child_exit']==pairs[1]['child_exit'],name+' owner-only difference'
 results.extend(pairs);(out/'paired-results.json').write_text(json.dumps(dict(scope='owner-only exact state comparison; serial numerical verdicts separate',results=results),indent=2)+'\n')
print('PASS paired canonical/SUM complete states and lifecycle; serial numerical verdicts preserved')
