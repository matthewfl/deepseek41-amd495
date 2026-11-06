#!/usr/bin/env python3
"""ONE baseline/candidate production-backend numerical/capture session; no timing."""
from pathlib import Path
import json,hashlib,fcntl,subprocess,os,time,threading,struct,signal
cache=Path.home()/'.cache/ds41-runs';p=cache/'hc-f32-rms-fusion-selector-composed-v1/ffn-qualification';out=p/'run-v2';out.mkdir(exist_ok=False);plan=json.loads((p/'plan.json').read_text());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();pins={**plan['libraries'],**plan['archives'],str(p/'fixture.cpp'):plan['fixture_sha256'],str(p/'check-selector-ffn'):plan['binary_sha256']};payload=cache/'prefill-native-big-payloads';payloadpins={str(payload/f'expert-{e}-{s}.bin'):sha(payload/f'expert-{e}-{s}.bin') for e in range(48) for s in range(6)};envbase=json.loads((cache/'selector-cachedscale-ffn-v1/plan.json').read_text())['environment'];records=[]
def checks():
 for f,h in {**pins,**payloadpins}.items():assert sha(f)==h,f
checks();reference=out/'canonical-full-reference.bin'
with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 t=time.monotonic();print('WAITflock max120',flush=True)
 while True:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:
   if time.monotonic()-t>120:raise RuntimeError('lockwait deadline NO GPU')
   time.sleep(.2)
 print('ACQUIREDflock ONEpairedqualification',flush=True)
 for arm in ['baseline','candidate']:
  d=out/arm;d.mkdir();stop=threading.Event();finished=threading.Event();record={'arm':arm,'pins':pins,'payloadpins':payloadpins,'no_retry':True}
  def sampler():
   with(d/'metrics.jsonl').open('w') as f:
    while not stop.is_set():
     a=time.monotonic_ns();b=Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();z=time.monotonic_ns();assert len(b)==264 and struct.unpack_from('<HBB',b)==(264,3,0);f.write(json.dumps({'mono_begin_ns':a,'mono_end_ns':z,'raw_hex':b.hex(),'header':[264,3,0],'filter_us':struct.unpack_from('<I',b,256)[0]})+'\n');f.flush();stop.wait(.05)
  def deadline(pid):
   if finished.wait(600):return
   parents={};record['deadline_fired']=True
   for f in Path('/proc').glob('[0-9]*/stat'):
    try:st=f.read_text();parents[int(f.parent.name)]=int(st[st.rfind(')')+2:].split()[1])
    except(FileNotFoundError,PermissionError,ProcessLookupError):pass
   tree={pid}
   for _ in range(len(parents)):
    n=tree|{x for x,pp in parents.items() if pp in tree}
    if n==tree:break
    tree=n
   for sig in [signal.SIGTERM,signal.SIGKILL]:
    for x in sorted(tree,reverse=True):
     try:os.kill(x,sig)
     except ProcessLookupError:pass
    if sig==signal.SIGTERM:time.sleep(5)
  env={k:v for k,v in os.environ.items() if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']};env.update(envbase);env.update(LD_LIBRARY_PATH=str(p/arm)+':/opt/rocm/lib',DS41_SELECTOR_REFERENCE=str(reference),DS41_SELECTOR_RECORD='1' if arm=='baseline' else '0');cmd=['timeout','--kill-after=5s','600s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','--args',str(p/'check-selector-ffn'),'--run',str(payload)];record.update(command=cmd,environment={**envbase,'LD_LIBRARY_PATH':env['LD_LIBRARY_PATH'],'DS41_SELECTOR_REFERENCE':str(reference),'DS41_SELECTOR_RECORD':env['DS41_SELECTOR_RECORD']});ldd=subprocess.check_output(['ldd',str(p/'check-selector-ffn')],env=env,text=True);ggml=[x for x in ldd.splitlines() if 'libggml' in x];assert len(ggml)==4 and all(str(p/arm) in x for x in ggml);record['private_resolution']=ggml;checks();th=threading.Thread(target=sampler);th.start();start=time.monotonic();print('RUN',arm,flush=True)
  try:
   with(d/'gdb.log').open('w') as log,(d/'stdout-marks.jsonl').open('w') as marks:
    child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,start_new_session=True);record['wrapper_pid']=child.pid;watch=threading.Thread(target=deadline,args=(child.pid,));watch.start()
    for line in child.stdout:log.write(line);log.flush();marks.write(json.dumps({'mono_ns':time.monotonic_ns(),'line':line.rstrip('\n')})+'\n');marks.flush()
    code=child.wait();finished.set();watch.join()
  finally:stop.set();th.join()
  record.update(returncode=code,elapsed_s=time.monotonic()-start);(d/'receipt.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record);print('TERMINAL',arm,code,flush=True);checks();assert code==0,'STOP: no retry'
  log=(d/'gdb.log').read_text();assert 'exited normally' in log and 'PASS integrated_selector_backend_full_outputs_capture_guards_immutable_refund' in log;assert 'EXTERNAL_REFERENCE record' in log and 'SCALE_STATE compact_gate_up_every_expert_row20distinct' in log
  if arm=='candidate':assert log.count('CAPTURE_NEW_KERNEL ')==1 and log.count('CAPTURE_REPLAY index')==2 and log.count('GUARD case')==10 and 'graph_and_exec_destroyed_before_owner_retirement1' in log
 receipt={'records':records,'reference_sha256':sha(reference),'reference_bytes':reference.stat().st_size,'all_checks_passed':True,'GPU_executed':True,'NO_timing_windows':True};(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('PASS ONEpairedsession baselinecandidatefullbytes capture2 guards10 refunds',flush=True)
