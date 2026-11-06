#!/usr/bin/env python3
"""ONE bounded two-case private GU run. No retries or source mutations."""
import pathlib,json,hashlib,fcntl,subprocess,os,threading,time,struct,re
p=pathlib.Path.home()/'.cache/ds41-runs/iq2-k256-compressed-lds-compile-v1';plan=json.loads((p/'plan.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();pins={str(p/'fixture'):plan['binary_sha256'],str(p/'selector-gu.cu'):plan['source_sha256'],str(p/'fixture.inc'):plan['fixture_sha256'],str(p/'selector-codebooks.inc'):plan['codebooks_sha256'],str(p/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out'):sha(p/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out'),str(p/'new-helper.cuh'):plan['new_helper_sha256'],**plan['DSO_hashes']};assert json.loads((p/'compile-gate.json').read_text())['status'].startswith('PASS')
def pincheck():
 for f,h in pins.items():assert sha(pathlib.Path(f))==h
pincheck();records=[]
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for q in [128,341]:
  out=p/f'q{q}';out.mkdir(exist_ok=False);stop=threading.Event()
  def sample():
   with(out/'metrics.jsonl').open('w') as f:
    while not stop.is_set():
     a=time.monotonic_ns();b=pathlib.Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();z=time.monotonic_ns();assert len(b)==264 and struct.unpack_from('<HBB',b)==(264,3,0);f.write(json.dumps({'mono_begin_ns':a,'mono_end_ns':z,'raw_hex':b.hex(),'header':list(struct.unpack_from('<HBB',b)),'filter_us':struct.unpack_from('<I',b,256)[0]})+'\n');f.flush();stop.wait(max(0,.05-(time.monotonic_ns()-a)/1e9))
  cmd=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','info sharedlibrary','--args',str(p/'fixture'),str(q)];env={k:v for k,v in os.environ.items() if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']};env['LD_LIBRARY_PATH']=str(p)+':/opt/rocm/lib';thread=threading.Thread(target=sample);thread.start()
  try:
   with(out/'gdb.log').open('w') as log,(out/'stdout-marks.jsonl').open('w') as marks:
    child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
    for line in child.stdout:marks.write(json.dumps({'mono_ns':time.monotonic_ns(),'line':line.rstrip('\n')})+'\n');marks.flush();log.write(line);log.flush()
    code=child.wait()
  finally:stop.set();thread.join()
  record={'queries':q,'command':cmd,'returncode':code,'pins':pins};records.append(record);(out/'run-receipt.json').write_text(json.dumps(record,indent=2)+'\n');print('q',q,'terminal',code,flush=True);pincheck()
  if code:break
  log=(out/'gdb.log').read_text();assert 'exited normally' in log and 'PASS canonical/cachedscale/rawK256 IQ2 GU' in log;assert len(re.findall(r'SCALE_STATE block\d+ rows36864 initial_or_changed1 min_distinct20 role_expert_row_block_varying1',log))==20;assert log.index('SCALE_STATE block19')<log.index('BEGIN phasewarmup');assert log.count('hidden_phasebefore_timing')==1 and log.count('hidden_phaseafter_timing')==1;im=re.findall(r'IMMUTABLE (\w+) bytes(\d+) fnv1a64([0-9a-f]+) exact1',log);assert len(im)==14 and im[:7]==im[7:]
plan.update(GPU_executed=True,cases=records);(p/'run-receipt.json').write_text(json.dumps(plan,indent=2)+'\n');print('ALL terminal; no automatic retry')
