#!/usr/bin/env python3
"""ONE frozen fullFFN run with lockdeadline/process-tree deadline; no rebuild/retry."""
import pathlib,json,hashlib,fcntl,subprocess,os,time,threading,struct,signal
p=pathlib.Path.home()/'.cache/ds41-runs/selector-cachedscale-ffn-v1';out=p/'run-v1';out.mkdir(exist_ok=False);plan=json.loads((p/'plan.json').read_text());gate=json.loads((p/'compile-gate.json').read_text());assert gate['status']=='PASS compile-only; NO GPU';sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();pins=gate['pins'];payload=pathlib.Path.home()/'.cache/ds41-runs/prefill-native-big-payloads';payloadpins={str(payload/f'expert-{e}-{s}.bin'):sha(payload/f'expert-{e}-{s}.bin') for e in range(48) for s in range(6)}
def check():
 for f,h in {**pins,**payloadpins}.items():assert sha(f)==h,f
check();cmd=['timeout','--kill-after=5s','600s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','--args',str(p/'check-selector-ffn'),'--run',str(payload)];env={k:v for k,v in os.environ.items() if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']};env.update(plan['environment']);assert env['LD_LIBRARY_PATH']==str(p/'runtime')+':/opt/rocm/lib';stop=threading.Event();finished=threading.Event();receipt={'command':cmd,'pins':pins,'payloadpins':payloadpins,'environment':plan['environment'],'no_retry':True,'lockwait_max_s':120,'process_tree_deadline_s':600,'GPU_executed':False};(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
def sample():
 with(out/'metrics.jsonl').open('w') as f:
  while not stop.is_set():
   a=time.monotonic_ns();b=pathlib.Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();z=time.monotonic_ns();assert len(b)==264 and struct.unpack_from('<HBB',b)==(264,3,0);f.write(json.dumps({'mono_begin_ns':a,'mono_end_ns':z,'raw_hex':b.hex(),'header':[264,3,0],'filter_us':struct.unpack_from('<I',b,256)[0]})+'\n');f.flush();stop.wait(.05)
def deadline(pid):
 if finished.wait(600):return
 receipt['deadline_fired']=True;parents={}
 for f in pathlib.Path('/proc').glob('[0-9]*/stat'):
  try:st=f.read_text();parents[int(f.parent.name)]=int(st[st.rfind(')')+2:].split()[1])
  except(FileNotFoundError,ProcessLookupError,PermissionError):pass
 tree={pid}
 for _ in range(len(parents)):
  n={x for x,parent in parents.items() if parent in tree};oldlen=len(tree);tree|=n
  if len(tree)==oldlen:break
 receipt['deadline_process_tree']=sorted(tree)
 for sig in [signal.SIGTERM,signal.SIGKILL]:
  for x in sorted(tree,reverse=True):
   try:os.kill(x,sig)
   except ProcessLookupError:pass
  if sig==signal.SIGTERM:time.sleep(5)
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 begin=time.monotonic();print('WAIT sharedflock max120s',flush=True)
 while True:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:
   if time.monotonic()-begin>=120:raise RuntimeError('sharedflock wait deadline; NO GPU started')
   time.sleep(.2)
 receipt['lockwait_s']=time.monotonic()-begin;print('ACQUIRED sharedflock; launching ONE frozen wholeFFN',flush=True);check();sampler=threading.Thread(target=sample);sampler.start();start=time.monotonic()
 try:
  with(out/'gdb.log').open('w') as log,(out/'stdout-marks.jsonl').open('w') as marks:
   child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,start_new_session=True);receipt['original_wrapper_pid']=child.pid;watcher=threading.Thread(target=deadline,args=(child.pid,));watcher.start();print('wrapper PID',child.pid,flush=True)
   for line in child.stdout:log.write(line);log.flush();marks.write(json.dumps({'mono_ns':time.monotonic_ns(),'line':line.rstrip('\n')})+'\n');marks.flush()
   code=child.wait();finished.set();watcher.join()
 finally:stop.set();sampler.join()
 receipt.update(returncode=code,elapsed_s=time.monotonic()-start,GPU_executed=True);(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');check();assert code==0,code
 log=(out/'gdb.log').read_text();assert 'exited normally' in log and 'PASS full_FFN_selector_BIG_modes01_outputs_hidden_routed_journals_immutable_refund' in log and 'POST_TIMING candidate_poisoned_exact1' in log;assert 'SCALE_STATE compact_gate_up_every_expert_row20distinct_K256_basehalfs validated1' in log;receipt['all_existing_checks_passed']=True;(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('TERMINAL',code,'alloracles/pins PASS; NO retry',flush=True)
