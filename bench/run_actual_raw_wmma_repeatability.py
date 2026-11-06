#!/usr/bin/env python3
import pathlib,subprocess,json,hashlib,struct,threading,time,fcntl,os
p=pathlib.Path.home()/'.cache/ds41-runs/raw-wmma-actual-repeatability-v1';plan=json.loads((p/'plan.json').read_text());frag=json.loads((p/'fragments.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();pins={'probe':plan['binary_sha256'],'actual-fragments.bf16':frag['payload_sha256'],'dyadic-fragments.bf16':frag['dyadic_payload_sha256']}
for n,h in pins.items():assert sha(p/n)==h
for file,h in {**plan['DSO_hashes'],**plan['immutable_files_sha256']}.items():assert sha(pathlib.Path(file))==h
assert plan['device_text_equal'];stop=threading.Event()
def sample():
 with(p/'metrics.jsonl').open('w') as f:
  while not stop.is_set():
   a=time.monotonic_ns();raw=pathlib.Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();b=time.monotonic_ns();assert len(raw)==264 and struct.unpack_from('<HBB',raw)==(264,3,0);f.write(json.dumps({'mono_begin_ns':a,'mono_end_ns':b,'raw_hex':raw.hex(),'header':list(struct.unpack_from('<HBB',raw)),'gfxclk_MHz_u16':struct.unpack_from('<H',raw,174)[0],'filter_us_u32':struct.unpack_from('<I',raw,256)[0]})+'\n');f.flush();stop.wait(max(0,.05-(time.monotonic_ns()-a)/1e9))
cmd=['timeout','--kill-after=5s','90s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','info sharedlibrary','--args',str(p/'probe'),'--run',str(p)]
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);thread=threading.Thread(target=sample);thread.start()
 try:
  with(p/'gdb.log').open('w') as log,(p/'stdout-marks.jsonl').open('w') as marks:
   process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env={k:v for k,v in os.environ.items() if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']})
   for line in process.stdout:marks.write(json.dumps({'mono_ns':time.monotonic_ns(),'line':line.rstrip('\n')})+'\n');marks.flush();log.write(line);log.flush()
   code=process.wait()
 finally:stop.set();thread.join()
for n,h in pins.items():assert sha(p/n)==h
for file,h in {**plan['DSO_hashes'],**plan['immutable_files_sha256']}.items():assert sha(pathlib.Path(file))==h
plan.update(run_command=cmd,returncode=code,GPU_executed=True,immutable_payloads_before_after=True);(p/'run-receipt.json').write_text(json.dumps(plan,indent=2)+'\n');print('GPU terminal',code)
