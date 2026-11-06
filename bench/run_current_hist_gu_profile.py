#!/usr/bin/env python3
import pathlib,json,os,subprocess,time,signal,hashlib,re,csv,math
p=pathlib.Path.home()/'.cache/ds41-runs/current-hist-gu-profile-v1';plan=json.loads((p/'plan.json').read_text())
assert os.environ.get('DS41_HIST_GPU_LOCK_HELD')=='1'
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
env=os.environ.copy()
for k in list(env):
 if k.startswith(('LUCE_','GGML_','DS41_','ROCP','ATT_','HSA_TOOLS','ROCTRACER','LD_PRELOAD','LD_AUDIT')):env.pop(k,None)
env.update(plan['environment']);env.update({'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
def arm_env(arm,name):
 e=env.copy()
 if arm=='uniform':e['DS41_HIST_UNIFORM']='1'
 else:e.pop('DS41_HIST_UNIFORM',None)
 e['DS41_NATIVE_MAPS']=str(p/(name+'-maps.txt'));return e
def runtime_check(name):
 text=(p/(name+'-maps.txt')).read_text()
 found={}
 for line in text.splitlines():
  if 'libamdhip64.so' in line or 'libhsa-runtime64.so' in line:
   path=pathlib.Path(line.split()[-1]);assert str(path) in plan['native_runtime_pins'],str(path)
   found[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();assert found[str(path)]==plan['native_runtime_pins'][str(path)]
 assert any('libamdhip64' in x for x in found)and any('libhsa-runtime64' in x for x in found)
 (p/(name+'-native-pins.json')).write_text(json.dumps(found,indent=2)+'\n')
def control_check(log,arm):
 assert f"CONTROL replay_mode={int(arm=='uniform')} source_global_counts_only=1 tokens=8192" in log
 assert "ROUTING scenario=0 native_routes=9751 total_routes=49152" in log
gdb=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt 8','--args']
for arm in ['hist','uniform']:
 name=arm+'-numerical';run(name,gdb+[str(p/'pipeline'),'--run'],env=arm_env(arm,name),limit=120);runtime_check(name)
 log=(p/(name+'.log')).read_text();control_check(log,arm);assert 'exited normally' in log and 'bitexact=1' in log and 'replay_NMSE=0' in log and 'IMMUTABLE all_referenced_weights=1' in log
for name,cmd in plan['profiles'].items():
 arm=name.split('-')[0];run(name,cmd,env=arm_env(arm,name),limit=120);runtime_check(name)
 files=list((p/name).glob('*counter_collection.csv'));assert len(files)==1,files
 counters=list(csv.DictReader(files[0].open()));assert len({r['Dispatch_Id']for r in counters})==1 and counters
 expected=set(cmd[cmd.index('--pmc')+1:cmd.index('--kernel-include-regex')]);assert {r['Counter_Name']for r in counters}==expected
 assert len({(r['Start_Timestamp'],r['End_Timestamp'])for r in counters})==1
 for row in counters:
  assert 'mmb_iq2_selector_routed_glu_kernel<128, 128, 32, 64, 48, true>'in row['Kernel_Name']
  assert int(row['Grid_Size'])==18*769*256 and int(row['Workgroup_Size'])==256 and int(row['Scratch_Size'])==0
  assert math.isfinite(float(row['Counter_Value'])) and float(row['Counter_Value'])>=0
 traces=list((p/name).glob('*kernel_trace.csv'));markers=list((p/name).glob('*marker_api_trace.csv'));assert len(traces)==len(markers)==1
 kernel=[r for r in csv.DictReader(traces[0].open())if r['Dispatch_Id']==counters[0]['Dispatch_Id']];assert len(kernel)==1
 kr=kernel[0];assert 'mmb_iq2_selector_routed_glu_kernel<128, 128, 32, 64, 48, true>' in kr['Kernel_Name']
 begin,end=int(counters[0]['Start_Timestamp']),int(counters[0]['End_Timestamp'])
 assert (begin,end)==(int(kr['Start_Timestamp']),int(kr['End_Timestamp']))
 scope=[r for r in csv.DictReader(markers[0].open())if r['Function']=='prefill_ffn scenario=0 mode=packed8192' and r['Process_Id']==counters[0]['Process_Id'] and int(r['Start_Timestamp'])<=begin<=end<=int(r['End_Timestamp'])];assert len(scope)==1
 (p/(name+'-selection.json')).write_text(json.dumps({'counter_dispatch':counters[0]['Dispatch_Id'],'kernel':kr,'scope':scope[0],'counter_names':sorted(expected),'CONTROL':arm},indent=2)+'\n')
 log=(p/(name+'.log')).read_text();control_check(log,arm);assert 'bitexact=1' in log and 'replay_NMSE=0' in log and 'IMMUTABLE all_referenced_weights=1' in log
for f,h in plan['pins'].items():assert hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()==h,f
(p/'execution.json').write_text(json.dumps({'normal':True,'prepost_pins':True,'scope':'2untraced numerical GDB then2separate groups x2arms; selected counteridentity/onepass integrity must be checked offline before any rate claim'},indent=2)+'\n');print('EXECUTION_PASS; counterselection analysis pending')
