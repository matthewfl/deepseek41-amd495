#!/usr/bin/env python3
"""Three preselected ALL winners; thirty-second warmup, read-only telemetry."""
import argparse,fcntl,hashlib,json,os,re,signal,subprocess,threading,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--artifact',type=Path,required=True);a=p.parse_args()
if not a.run:p.error('explicit --run required')
out=a.artifact.resolve();discovery=out.parent/'rocm714-all-v1';base=json.loads((out.parent/'rocm714-vendor-plan-v2/PLAN.json').read_text());arm=base['arms']['wheel714']
env=os.environ.copy()
for k in arm['unset_environment']:env.pop(k,None)
env.update(arm['set_environment']);env['DS41_LT_SCREEN_SECONDS']='15';env.pop('DS41_LT_QUERY_ONLY',None)
script=out.parent/'rocm714-vendor-plan-v2/capture-maps.gdb';binary=out/'external-output-b'
paths=[]
for dev in Path('/sys/class/drm').glob('card[0-9]*/device'):
 for pattern in ['hwmon/hwmon*/freq1_input','hwmon/hwmon*/power1_average','hwmon/hwmon*/power1_input']:
  paths.extend(x for x in dev.glob(pattern)if x.is_file())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
receipt={'status':'running','start':time.time(),'source_sha256':sha(Path(__file__).with_name('external_wmma_output_b_host.cu')),'binary_sha256':sha(binary),'cases':[],'environment':arm['set_environment'],'scope':'30s three-arm whole-operation warmup, six final target600ms windows per arm, no power/clock changes'}
with Path('/home/llm-server/.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for role,rows in [('out_b',2048)]:
  stem=f'{role}-{rows}';text=(discovery/(stem+'.log')).read_text();m=re.search(r'COVERAGE complete=1 .*?best_algo_id=(\d+)',text)
  if not m:raise RuntimeError('incomplete shortlist')
  env['DS41_LT_ONLY_ALGO_ID']=m[1];env['DS41_VENDOR_MAPS']=str(out/(stem+'.maps'))
  case={'role':role,'rows':rows,'algo_id':int(m[1]),'start':time.time()};receipt['cases'].append(case)
  stop=threading.Event()
  def sample():
   with(out/(stem+'.telemetry.jsonl')).open('w')as log:
    while not stop.is_set():
     v={}
     for path in paths:
      try:v[str(path)]=path.read_text().strip()
      except OSError:pass
     log.write(json.dumps({'monotonic_ns':time.monotonic_ns(),'values':v})+'\n');log.flush();stop.wait(.05)
  t=threading.Thread(target=sample);t.start()
  cmd=['gdb','--batch','--return-child-result','-x',str(script),'--args',str(binary),role,str(rows)];case['argv']=cmd
  try:
   with(out/(stem+'.log')).open('w')as log,(out/(stem+'.events.jsonl')).open('w')as events:
    proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
    def timeout():
     if proc.poll()is None:os.killpg(proc.pid,signal.SIGKILL)
    timer=threading.Timer(100,timeout);timer.start()
    try:
     for line in proc.stdout:
      log.write(line);log.flush();events.write(json.dumps({'monotonic_ns':time.monotonic_ns(),'line':line.rstrip()})+'\n');events.flush()
     code=proc.wait()
    finally:timer.cancel()
   case.update(exit_code=code,end=time.time())
   if code:raise RuntimeError(f'{stem}: {code}')
   txt=(out/(stem+'.log')).read_text()
   if txt.count('FINAL_ALL_WINDOW ')!=6 or txt.count('FULL_CHECK external=1')!=2 or 'WARMUP_END'not in txt:raise RuntimeError('missing timing/numerical receipt')
   maps=Path(env['DS41_VENDOR_MAPS']).read_text()
   for name in ['libhipblas.so','libhipblaslt.so','librocblas.so','libamdhip64.so','libhsa-runtime64.so']:
    lines=[s for s in maps.splitlines()if name in s]
    if not lines or any('/opt/rocm/'in s for s in lines):raise RuntimeError('mixed/missing runtime maps')
  except Exception as exc:
   case['error']=str(exc);receipt['status']='failed';(out/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n');raise
  finally:stop.set();t.join()
  (out/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n')
 receipt.update(status='terminal0',end=time.time(),binary_sha256_after=sha(binary))
 (out/'execution.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('PASS external OutputB numerical and all-cost qualification')
