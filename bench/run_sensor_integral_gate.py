#!/usr/bin/env python3
import pathlib,os,json,subprocess,fcntl,threading,time,struct,hashlib,sys
p=pathlib.Path(sys.argv[1]);plan=json.loads((p/'plan.json').read_text());assert plan['device_text_equal'];assert hashlib.sha256((p/plan.get('executable','probe')).read_bytes()).hexdigest()==plan['binary_sha256']
for file,expected in plan.get('DSO_hashes',{}).items():assert hashlib.sha256(pathlib.Path(file).read_bytes()).hexdigest()==expected
cmd=['timeout','--kill-after=5s','90s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','info sharedlibrary','--args',str(p/plan.get('executable','probe')),'--run',*plan.get('arguments',[])];stop=threading.Event()
def sample():
 with (p/'metrics.jsonl').open('w') as f:
  while not stop.is_set():
   begin=time.monotonic_ns();raw=pathlib.Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();end=time.monotonic_ns();assert len(raw)==264 and struct.unpack_from('<HBB',raw)==(264,3,0)
   r={'mono_begin_ns':begin,'mono_end_ns':end,'raw_hex':raw.hex(),'header':list(struct.unpack_from('<HBB',raw)),'dram_reads_u16':struct.unpack_from('<H',raw,94)[0],'dram_writes_u16':struct.unpack_from('<H',raw,96)[0],'filter_us_u32':struct.unpack_from('<I',raw,256)[0],'gfxclk_MHz_u16':struct.unpack_from('<H',raw,174)[0],'driver_boot_timestamp_ns':struct.unpack_from('<Q',raw,104)[0]};f.write(json.dumps(r)+'\n');f.flush();stop.wait(max(0,.05-(time.monotonic_ns()-begin)/1e9))
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);sampler=threading.Thread(target=sample);sampler.start()
 try:
  with (p/'gdb.log').open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=dict({k:v for k,v in os.environ.items() if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']},**plan.get('environment',{})))
 finally:stop.set();sampler.join()
for file,expected in plan.get('DSO_hashes',{}).items():assert hashlib.sha256(pathlib.Path(file).read_bytes()).hexdigest()==expected
plan.update(run_command=cmd,returncode=r.returncode,GPU_executed=True);(p/'run-receipt.json').write_text(json.dumps(plan,indent=2)+'\n');print('GPU terminal',r.returncode)
