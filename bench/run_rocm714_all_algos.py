#!/usr/bin/env python3
"""Explicit, bounded three-shape 7.14 ALL-algorithm screen; no production changes."""
import argparse, fcntl, hashlib, json, os, signal, subprocess, time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--artifact',type=Path,required=True);a=p.parse_args()
if not a.run:p.error('explicit --run required')
out=a.artifact.resolve();plan=json.loads(Path('/home/llm-server/.cache/ds41-runs/rocm714-vendor-plan-v2/PLAN.json').read_text())
env=os.environ.copy();arm=plan['arms']['wheel714']
for key in arm['unset_environment']:env.pop(key,None)
env.update(arm['set_environment']);env['DS41_LT_SCREEN_SECONDS']='120';env.pop('DS41_LT_QUERY_ONLY',None)
binary=out/'lt-all-bf16';script=Path('/home/llm-server/.cache/ds41-runs/rocm714-vendor-plan-v2/capture-maps.gdb')
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
receipt={'status':'running','start':time.time(),'source_sha256':sha(Path(__file__).with_name('prefill_bf16_lt_714_all_algos.cu')),'binary_sha256':sha(binary),'environment':{k:env[k]for k in arm['set_environment']},'cases':[],'scope':'7.14 coherent math/runtime only, BF16ABCD F32acc TN; ALL eligible default solutions <=256MiB, no splitK/WGM tuning'}
with Path('/home/llm-server/.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for role,rows in [('q_b',2048),('out_b',2048),('shared_gu',8192)]:
  stem=f'{role}-{rows}';env['DS41_VENDOR_MAPS']=str(out/(stem+'.maps'))
  cmd=['gdb','--batch','--return-child-result','-x',str(script),'--args',str(binary),role,str(rows)]
  case={'role':role,'rows':rows,'argv':cmd,'start':time.time()};receipt['cases'].append(case)
  try:
   with(out/(stem+'.log')).open('w')as log:
    proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:code=proc.wait(timeout=200)
    except subprocess.TimeoutExpired:
     os.killpg(proc.pid,signal.SIGTERM)
     try:proc.wait(timeout=5)
     except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
     raise
   case.update(exit_code=code,end=time.time())
   if code:raise RuntimeError(f'{stem} failed: {code}')
   text=(out/(stem+'.log')).read_text()
   if 'CHECK role='not in text or 'ROOFLINE role='not in text:raise RuntimeError('missing numerical or timing receipt')
   maps=Path(env['DS41_VENDOR_MAPS']).read_text()
   for name in ['libhipblas.so','libhipblaslt.so','librocblas.so','libamdhip64.so','libhsa-runtime64.so']:
    lines=[s for s in maps.splitlines()if name in s]
    if not lines or any('/opt/rocm/'in s for s in lines):raise RuntimeError(f'mixed/missing runtime mapping: {name}')
  except Exception as exc:
   case['error']=str(exc);receipt['status']='failed';(out/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n');raise
  (out/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n')
 receipt.update(status='terminal0',end=time.time(),binary_sha256_after=sha(binary))
 (out/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('PASS three numerical-gated 7.14 ALL screens; see per-algorithm logs')
