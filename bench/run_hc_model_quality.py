#!/usr/bin/env python3
"""One root-authorized OFF/ON model screen, immutable binary, no retry."""
import pathlib,json,hashlib,subprocess,fcntl,os,time,signal,threading,csv,re
h=pathlib.Path.home()/'.cache/ds41-runs';p=h/'hc-model-quality-v3';out=p/'run-v3';out.mkdir(exist_ok=False);j=json.load(open(p/'plan.json'));gate=json.load(open(p/'compile-gate.json'));sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();pins={**j['pins'],str(p/'driver'):gate['binary_sha256'],str(p/'prompts.json'):sha(p/'prompts.json')};assert all(sha(f)==v for f,v in pins.items());sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';results=[]
# Pin all external payload identities without rereading the huge model tensor payload.
model=pathlib.Path(j['model']);paths=[model,pathlib.Path(j['environment']['LUCE_DS41_CHECKPOINT_CATALOG'])] if 'LUCE_DS41_CHECKPOINT_CATALOG'in j['environment']else[model]
sidecar=j['environment'].get('LUCE_DS41_EXPERT_SIDECARS')
if sidecar:paths.extend(x for x in pathlib.Path(sidecar).rglob('*')if x.is_file())
external={str(f):[f.stat().st_dev,f.stat().st_ino,f.stat().st_size,f.stat().st_mtime_ns,f.stat().st_ctime_ns]for f in paths}
def killtree(pid):
 parents={}
 for f in pathlib.Path('/proc').glob('[0-9]*/stat'):
  try:s=f.read_text();parents[int(f.parent.name)]=int(s[s.rfind(')')+2:].split()[1])
  except(FileNotFoundError,ProcessLookupError,PermissionError):pass
 tree={pid}
 while True:
  n=tree|{x for x,pp in parents.items()if pp in tree}
  if n==tree:break
  tree=n
 for sig in [signal.SIGTERM,signal.SIGKILL]:
  for x in sorted(tree,reverse=True):
   try:os.kill(x,sig)
   except ProcessLookupError:pass
  if sig==signal.SIGTERM:time.sleep(3)
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock,(pathlib.Path.home()/'.cache/ds41-model-quality.lock').open('a')as model_lock:
 fcntl.flock(model_lock,fcntl.LOCK_EX)
 print('WAIT_LOCK',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);print('LOCKED',flush=True)
 for arm in ['OFF','ON']:
  d=out/arm;d.mkdir();data=d/'data';data.mkdir();env={k:v for k,v in os.environ.items()if k not in ['LD_PRELOAD','ROCP_TOOL_LIB','ROCPROFILER_PRELOAD_LIBRARIES','HSA_TOOLS_LIB']};env.update(j['environment']);env.update(DS41_HC_MODEL_QUALITY_RUN='1',LUCE_DS41_HC_F32_RMS_DOT='0'if arm=='OFF'else'1',LD_LIBRARY_PATH=str(p/'runtime')+':/opt/rocm/lib:'+str(sdk/'lib'),OPENBLAS_NUM_THREADS='32');gdb=d/'gdb.commands';gdb.write_text('set pagination off\nset print thread-events off\nset auto-solib-add off\ncatch throw\ncommands\nsilent\nbt 16\ncontinue\nend\nrun\nthread apply all bt 12\n')
  native_maps={}
  for line in subprocess.check_output(['ldd',str(p/'driver')],env=env,text=True).splitlines():
   if 'libamdhip64.so' in line or 'libhsa-runtime64.so' in line:
    f=pathlib.Path(line.split('=>')[1].strip().split()[0]);assert str(f).startswith('/opt/rocm/lib/');native_maps[f.name.split('.so')[0]]=str(f.resolve());pins[str(f)]=sha(f)
  assert len(native_maps)==2
  cmd=['timeout' ,'--kill-after=5s','900s','gdb','--batch','--return-child-result','-x',str(gdb),'--args','/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--kernel-trace','--marker-trace','--hip-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(d/'sdk'),'--output-file','quality','--',str(p/'driver'),'--run',str(p/'prompts.json'),str(data)]
  (d/'plan.json').write_text(json.dumps({'command':cmd,'environment':env,'pins':pins,'external_stat_pins':external,'expected_native_runtime_maps':native_maps,'ready_forward_deadline_s':180,'startup_deadline_s':600},indent=2)+'\n');done=threading.Event();ready=threading.Event();t=time.monotonic()
  with(d/'gdb.log').open('w')as log:
   child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,start_new_session=True);print('RUN',arm,'PROCESS',child.pid,flush=True)
   def deadline():
    if not ready.wait(600):
     if not done.is_set():killtree(child.pid)
     return
    if not done.wait(180):killtree(child.pid)
   watch=threading.Thread(target=deadline);watch.start()
   inferior=None;maps_checked=False
   try:
    for line in child.stdout:
     log.write(line);log.flush()
     match=re.search(r'process (\d+) is executing new program:',line)
     if match:inferior=int(match.group(1))
     if not maps_checked and inferior and 'ggml_cuda_init: found' in line:
      maps=pathlib.Path('/proc')/str(inferior)/'maps';text=maps.read_text();(d/'actual-loaded-maps.txt').write_text(text)
      actual={str(pathlib.Path(z.split()[-1]).resolve())for z in text.splitlines()if len(z.split())>=6 and z.split()[-1].startswith('/')}
      assert all(f in actual for f in native_maps.values()),'actual native HIP/HSA maps'
      assert not any(str(sdk/'lib')in f and ('libamdhip64' in f or 'libhsa-runtime64'in f)for f in actual),'no SDK runtime substitution'
      maps_checked=True

     if 'OWNER_FREEZE fingerprint'in line:ready.set()
    code=child.wait();done.set();ready.set();watch.join()
   except BaseException:
    killtree(child.pid);child.wait();done.set();ready.set();watch.join();raise
  unchanged=all(sha(f)==v for f,v in pins.items());record={'arm':arm,'exit':code,'wall_s':time.monotonic()-t,'pins_equal':unchanged};(d/'run-result.json').write_text(json.dumps(record,indent=2)+'\n');print('TERMINAL',arm,json.dumps(record),flush=True);assert code==0 and unchanged,'STOP no retry';assert maps_checked,'runtime maps observed';assert 'ALL_CHECKS_PASS actual_model_HC_fixed_roster_forceddecode'in (d/'gdb.log').read_text()
  receipt=json.load(open(data/'quality-receipt.json'));results.append(receipt)
  csvs=list((d/'sdk').glob('*kernel_trace.csv'));rows=[x for f in csvs for x in csv.DictReader(open(f))];partial=sum(x['Kernel_Name']=='ds4_hc_f32_partial'for x in rows);finish=sum(x['Kernel_Name']=='ds4_hc_f32_finish'for x in rows);assert partial==finish and (partial==0 if arm=='OFF'else partial>0),'actual fusion dispatch identity';record.update(partial=partial,finish=finish);(d/'run-result.json').write_text(json.dumps(record,indent=2)+'\n')
  assert all([pathlib.Path(f).stat().st_dev,pathlib.Path(f).stat().st_ino,pathlib.Path(f).stat().st_size,pathlib.Path(f).stat().st_mtime_ns,pathlib.Path(f).stat().st_ctime_ns]==v for f,v in external.items()),'immutable external sources'
 assert results[0]['roster_fingerprint']==results[1]['roster_fingerprint'],'same OFF/ON expert content roster'
print('MODEL_CAPTURE_COMPLETE fingerprints_equal1 no automatic quality verdict',flush=True)
