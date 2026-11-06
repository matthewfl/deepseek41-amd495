#!/usr/bin/env python3
"""One authorized fixed QB/GU coexecution run; no retry or profiling."""
import pathlib,json,hashlib,fcntl,subprocess,os,threading,time,struct,re
p=pathlib.Path.home()/'.cache/ds41-runs/qb-selector-gu-coexec-profile-v1'
plan=json.loads((p/'plan.json').read_text());gate=json.loads((p/'compile-gate.json').read_text());sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
pins={**gate['pins'],str(p/'selector-gu.cu'):sha(p/'selector-gu.cu'),str(p/'fixture.inc'):sha(p/'fixture.inc'),str(p/'selector-codebooks.inc'):sha(p/'selector-codebooks.inc'),str(p/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out'):sha(p/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out')}
def pincheck():
 for f,h in pins.items():assert sha(f)==h,(f,'changed')
assert all(v['equal'] for v in gate['section_identity'].values())
pincheck();out=p/'run-v1';out.mkdir(exist_ok=False)
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);pincheck();stop=threading.Event();errors=[]
 def sample():
  try:
   with(out/'metrics.jsonl').open('w')as f:
    while not stop.is_set():
     a=time.monotonic_ns();b=pathlib.Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();z=time.monotonic_ns();assert len(b)==264 and struct.unpack_from('<HBB',b)==(264,3,0);f.write(json.dumps({'mono_begin_ns':a,'mono_end_ns':z,'raw_hex':b.hex(),'header':list(struct.unpack_from('<HBB',b)),'filter_us':struct.unpack_from('<I',b,256)[0]})+'\n');f.flush();stop.wait(max(0,.05-(time.monotonic_ns()-a)/1e9))
  except Exception as e:errors.append(repr(e))
 cmd=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt','-ex','info sharedlibrary','--args','/usr/bin/python3',str(pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14/bin/rocprofv3'),'--rocm-root',str(pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14'),'--kernel-trace','--marker-trace','--hip-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'sdk'),'--output-file','qb-gu','--',str(p/'fixture')]
 env={k:v for k,v in os.environ.items()if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']};env.update(LD_LIBRARY_PATH=str(p)+':'+str(pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14/lib')+':/opt/rocm/lib',OMP_NUM_THREADS='32',OPENBLAS_NUM_THREADS='32',GGML_CUDA_DISABLE_GRAPHS='1')
 thread=threading.Thread(target=sample);thread.start();t0=time.monotonic()
 try:
  with(out/'gdb.log').open('w')as log,(out/'stdout-marks.jsonl').open('w')as marks:
   child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,start_new_session=True,cwd=out)
   print('START',child.pid,out,flush=True)
   for line in child.stdout:marks.write(json.dumps({'mono_ns':time.monotonic_ns(),'line':line.rstrip('\n')})+'\n');marks.flush();log.write(line);log.flush()
   code=child.wait()
 finally:stop.set();thread.join()
 pincheck();receipt={'command':cmd,'returncode':code,'wall_seconds':time.monotonic()-t0,'pins_before_after_equal':True,'pins':pins,'metrics_errors':errors,'process_tree_deadline_seconds':120,'kill_grace_seconds':5};(out/'run-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('TERMINAL',code,flush=True)
 assert code==0 and not errors
 log=(out/'gdb.log').read_text();assert 'exited normally'in log and 'PASS QB_selector_GU_coexec'in log
 assert log.count('hidden_phasebefore_timing')==1 and log.count('hidden_phaseafter_timing')==1
 im=re.findall(r'IMMUTABLE (\w+) bytes(\d+) fnv1a64([0-9a-f]+) exact1',log);assert len(im)==14 and im[:7]==im[7:]
 assert len(re.findall('PACKET_CHECK mode',log))==4
 assert len(re.findall('WINDOW phasetiming',log))==0
print('PASS all qualification gates; no automatic retry or additional profiling',flush=True)
