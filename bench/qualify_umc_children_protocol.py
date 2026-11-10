#!/usr/bin/env python3
"""User-only protocol/oracle qualification. No hardware-counter access or receipts."""
import argparse,fcntl,hashlib,json,os,selectors,signal,subprocess,time,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--jobs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if not a.run:p.error('explicit --run required')
assert os.getuid()==1001 and os.geteuid()==1001
out=a.output.resolve();out.mkdir(exist_ok=False);jobs=json.loads(a.jobs.read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(pins):
 actual={p:sha(p)for p in pins}
 if actual!=pins:raise RuntimeError('artifact pin mismatch')
 return actual
receipt={'scope':'unprivileged protocol and numerical qualification ONLY; no MSR access, no calibration gate, no physical DDR counters','status':'running','controller_pid':os.getpid(),'uid':os.getuid(),'jobs':[]}
def save():(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
started=time.monotonic();save()
with Path('/home/llm-server/.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for job in jobs:
  if time.monotonic()-started>=480:raise RuntimeError('overall480s deadline')
  job_started=time.monotonic()
  jr={'name':job['name'],'pins_before':verify(job['pins']),'events':[]};receipt['jobs'].append(jr);save()
  env=os.environ.copy()
  for k in ['LD_PRELOAD','HSA_TOOLS_LIB','ROCP_TOOL_LIB','ROCPROFILER_PRELOAD_LIBRARIES']:env.pop(k,None)
  env.update(job['environment'])
  cmd=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt 8','--args',*job['argv']]
  jr['argv']=cmd;proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,start_new_session=True);jr['gdb_pid']=proc.pid
  tracked={proc.pid}
  def descendants():
   parents={}
   for f in Path('/proc').glob('[0-9]*/stat'):
    try:parents[int(f.parent.name)]=int(f.read_text().rsplit(') ',1)[1].split()[1])
    except (OSError,ValueError,IndexError):pass
   while True:
    n=len(tracked);tracked.update(pid for pid,parent in parents.items() if parent in tracked)
    if len(tracked)==n:break
  sel=selectors.DefaultSelector();sel.register(proc.stdout,selectors.EVENT_READ);buf=b'';phase_index=0;state='READY';passed=False;deadline=min(job_started+240,time.monotonic()+job['startup_timeout_s'])
  try:
   with(out/(job['name']+'.log')).open('wb')as log:
    while True:
     descendants()
     if time.monotonic()>deadline:raise RuntimeError(f'{job["name"]} deadline while waiting {state}')
     ready=sel.select(min(.2,max(.001,deadline-time.monotonic())))
     if not ready:
      if proc.poll()is not None:break
      continue
     data=os.read(proc.stdout.fileno(),65536)
     if not data:break
     log.write(data);log.flush();buf+=data
     while b'\n'in buf:
      line,buf=buf.split(b'\n',1)
      if not line.startswith(b'{'):continue
      obj=json.loads(line);jr['events'].append({'monotonic_ns':time.monotonic_ns(),'message':obj})
      typ=obj.get('type')
      if typ=='PASS':
       if state!='READY'or phase_index!=len(job['phases']):raise RuntimeError('early PASS')
       if not obj.get('numerical_pass') or not obj.get('guards_pass'):raise RuntimeError('missing numerical/guard PASS fields')
       if job['name']=='ffn' and not obj.get('immutable_pass'):raise RuntimeError('missing FFN immutable PASS')
       passed=True;state='EXIT';deadline=min(job_started+240,time.monotonic()+job['exit_timeout_s']);continue
      if phase_index>=len(job['phases']):raise RuntimeError('extra phase')
      phase=job['phases'][phase_index]['name']
      if obj.get('phase')!=phase or typ!=state:raise RuntimeError(f'bad phase order {obj}')
      if typ=='READY':
       reply={'type':'GO','phase':phase};state='DONE';deadline=min(job_started+240,time.monotonic()+job['phases'][phase_index]['timeout_s'])
      elif typ=='DONE':
       if obj.get('traffic_kind')=='idle':
        if obj['gpu_ms']!=0 or obj['repeats']!=0:raise RuntimeError('invalid idle interval')
       elif not math.isfinite(obj['gpu_ms'])or obj['gpu_ms']<=0 or not isinstance(obj['repeats'],int)or obj['repeats']<=0:raise RuntimeError('invalid work interval')
       reply={'type':'ACK','phase':phase};state='READY';phase_index+=1;deadline=min(job_started+240,time.monotonic()+job['startup_timeout_s'])
      else:raise RuntimeError('unexpected protocol')
      proc.stdin.write((json.dumps(reply)+'\n').encode());proc.stdin.flush();jr['events'].append({'monotonic_ns':time.monotonic_ns(),'sent':reply});save()
   code=proc.wait(timeout=max(.1,min(10,deadline-time.monotonic())));jr['exit_code']=code;jr['passed']=passed
   text=(out/(job['name']+'.log')).read_text(errors='replace')
   if code or not passed or 'exited normally'not in text:raise RuntimeError('missing normal GDB/oracle termination')
   if job['name']=='ffn':
    if 'MAPPED_REFUND complete=1 used=0 physical=0' not in text or 'BACKING_EQUIVALENCE full_output_words=83865600 bitexact=1' not in text:raise RuntimeError('missing mapped owner refund or backing equivalence')
   jr['pins_after']=verify(job['pins']);save()
  except Exception as exc:
   descendants()
   for pid in tracked:
    try:os.kill(pid,signal.SIGKILL)
    except ProcessLookupError:pass
   proc.wait()
   jr.update(error=str(exc),exit_code=proc.returncode);receipt['status']='failed';save();raise
  finally:sel.close()
 receipt.update(status='terminal0',duration_seconds=time.monotonic()-started);save()
print('PASS memory and paired-native/mapped FFN children: protocol+normal GDB exits+oracles; NO hardware counters')
