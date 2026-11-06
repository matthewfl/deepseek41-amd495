#!/usr/bin/env python3
"""Fixed packed-native qualification driver; inherited shared lock required."""
import pathlib,json,os,subprocess,time,signal,hashlib,re,sys
p=pathlib.Path.home()/'.cache/ds41-runs/native-packed-bf16-compile-v1/qualification'
plan=json.loads((p/'plan.json').read_text())
assert os.environ.get('DS41_PACKED_NATIVE_LOCK_HELD')=='1'
signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
records=[]
def run(name,cmd,env=None,cwd=None,limit=90):
 t=time.time()
 if (p/'STOP').exists():raise RuntimeError('Stop requested between children')
 with (p/(name+'.log')).open('w')as f:
  process=subprocess.Popen(cmd,env=env,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  tracked={process.pid};groups={process.pid}
  def descendants():
   parents={}
   for proc in pathlib.Path('/proc').glob('[0-9]*'):
    try:parents[int(proc.name)]=int((proc/'stat').read_text().rsplit(') ',1)[1].split()[1])
    except (OSError,ValueError,IndexError):pass
   changed=True
   while changed:
    before=len(tracked);tracked.update(pid for pid,parent in parents.items()if parent in tracked);changed=len(tracked)!=before
   for pid in tracked:
    try:groups.add(os.getpgid(pid))
    except ProcessLookupError:pass
  try:
   deadline=time.monotonic()+limit
   while process.poll() is None:
    descendants()
    if time.monotonic()>deadline:raise subprocess.TimeoutExpired(cmd,limit)
    time.sleep(.02)
   rc=process.returncode
  finally:
   # GDB inferiors may use a different PGID. Track descendants throughout,
   # then kill/reap all known groups/PIDs before releasing the outer flock.
   descendants()
   for pgid in groups:
    if pgid==os.getpgrp():continue
    try:os.killpg(pgid,signal.SIGKILL)
    except ProcessLookupError:pass
   for pid in tracked:
    try:os.kill(pid,signal.SIGKILL)
    except ProcessLookupError:pass
   process.wait()
   for _ in range(100):
    live=[]
    for pid in tracked:
     try:
      if pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()[0]!='Z':live.append(pid)
     except OSError:pass
    if not live:break
    time.sleep(.01)
   assert not live,('surviving child processes',live)
 records.append({'name':name,'returncode':rc,'seconds':time.time()-t});(p/'run-completion.json').write_text(json.dumps(records,indent=2));assert rc==0,name

for f,h in plan['pins'].items():assert hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()==h,f
if sys.argv[1]=='build':
 run('link',plan['link'],cwd=plan['link_cwd'],limit=60)
 for rows,cmd in plan['host_commands'].items():run('hostcompile-'+rows,cmd,limit=90)
 run('decodecompile',plan['decode_compile'],limit=60)
 for exe in ['pipeline-256','pipeline-682','pipeline-2048','decode-check']:
  f=p/exe;plan['pins'][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
 f=p/'candidate/libggml-hip.so.0';plan['pins'][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
 (p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('BUILD_PASS pinned_executables=4');raise SystemExit(0)
gdb=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt 8','--args']
env=os.environ.copy()
for key in list(env):
 if key.startswith(('LD_PRELOAD','LD_AUDIT','ROCP','ATT_','HSA_TOOLS','ROCTRACER','GGML_','LUCE_','DS41_')):env.pop(key,None)
env.update(plan['production_environment'])
env.update({'LD_LIBRARY_PATH':str(p/'baseline')+':/opt/rocm/lib','DS41_FFN_NATIVE_DIR':str(pathlib.Path.home()/'.cache/ds41-runs/prefill-native-big-payloads'),'DS41_FFN_EVENT_REPEATS':'9'})
run('decode-gdb',gdb+[str(p/'decode-check')],env=env,limit=30)
assert 'PASS baseline_candidate_allbits=1' in (p/'decode-gdb.log').read_text()
results=[];hashes={}
for rows in [256,682,2048]:
 for turn,arm in enumerate(['baseline','candidate','candidate','baseline']*2):
  name=f'T{rows}-{turn}-{arm}';e=env.copy();e['LD_LIBRARY_PATH']=str(p/arm)+':/opt/rocm/lib'
  if rows!=2048:e['DS41_NATIVE_HEAVY']='1'
  else:e.pop('DS41_NATIVE_HEAVY',None)
  e['DS41_FFN_OUTPUT_DUMP']=str(p/'final.bin');e['DS41_NATIVE_HIDDEN_DUMP']=str(p/'hidden.bin')
  run(name,gdb+[str(p/('pipeline-'+str(rows))),'--run'],env=e,limit=180)
  log=(p/(name+'.log')).read_text();assert 'exited normally' in log and 'IMMUTABLE all_referenced_weights=1' in log
  parsed=[dict(re.findall(r'(\w+)=([^ ]+)',x))for x in log.splitlines()if x.startswith('RESULT ')]
  assert len(parsed)==3 and all(x['bitexact']=='1' and float(x['replay_NMSE'])==0 for x in parsed)
  h={}
  for kind in ['hidden','final']:
   z=hashlib.sha256()
   with(p/(kind+'.bin')).open('rb')as f:
    for part in iter(lambda:f.read(8<<20),b''):z.update(part)
   h[kind]=z.hexdigest()
  if rows not in hashes:hashes[rows]=h
  assert hashes[rows]==h,'complete hidden/final cross-library mismatch'
  if turn in [0,1]:
   run(name+'-FP64',['python3','/home/llm-server/ds41-hc-fusion/bench/check_native_packed_spots.py',str(p)],env=e,limit=45)
   (p/(name+'-FP64.json')).write_bytes((p/'FP64-spots.json').read_bytes())
  results.append({'rows':rows,'turn':turn,'arm':arm,'timings':parsed,'hashes':h});(p/'results.json').write_text(json.dumps(results,indent=2)+'\n')
for f,h in plan['pins'].items():assert hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()==h,f
print('QUALIFICATION_EXECUTION_PASS all24GDB fullhidden_final replay immutable; timing gate separate')
