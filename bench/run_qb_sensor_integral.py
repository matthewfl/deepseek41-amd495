#!/usr/bin/env python3
"""ONE fixed QB sensor capture, low-range abort; no retries/profiling."""
from pathlib import Path
import json,hashlib,fcntl,subprocess,threading,os,time,struct,signal
p=Path.home()/'.cache/ds41-runs/qb-sensor-integral-v1';plan=json.loads((p/'plan.json').read_text());pins={**plan['pins'],str(p/'fixture'):plan['binary_sha256'],str(p/'fixture.cpp'):plan['source_sha256']};sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
def check():
 for f,h in pins.items():assert sha(f)==h,f
check();stop=threading.Event();errors=[];aborted=[];child=None
cmd=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(p/'fixture')]
def sample():
 try:
  with(p/'metrics.jsonl').open('x')as f:
   while not stop.is_set():
    a=time.monotonic_ns();b=Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();z=time.monotonic_ns();assert len(b)==264 and struct.unpack_from('<HBB',b)==(264,3,0);reads=struct.unpack_from('<H',b,94)[0];r={'mono_begin_ns':a,'mono_end_ns':z,'raw_hex':b.hex(),'header':list(struct.unpack_from('<HBB',b)),'dram_reads_u16':reads,'dram_writes_u16':struct.unpack_from('<H',b,96)[0],'filter_us_u32':struct.unpack_from('<I',b,256)[0],'gfxclk_MHz_u16':struct.unpack_from('<H',b,174)[0],'driver_boot_timestamp_ns':struct.unpack_from('<Q',b,104)[0]};f.write(json.dumps(r)+'\n');f.flush()
    if reads>=60000:
     aborted.append({'reason':'rawread>=60000','mono_ns':a,'raw':reads})
     if child is not None:os.killpg(child.pid,signal.SIGTERM)
     return
    stop.wait(max(0,.05-(time.monotonic_ns()-a)/1e9))
 except Exception as e:errors.append(repr(e))
with(Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);check();t0=time.monotonic()
 with(p/'gdb.log').open('x')as f:
  env={k:v for k,v in os.environ.items()if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']};env.update(LD_LIBRARY_PATH='/opt/rocm/lib',OMP_NUM_THREADS='32',OPENBLAS_NUM_THREADS='32');child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True);thread=threading.Thread(target=sample);thread.start();print('START',child.pid,p,flush=True)
  try:code=child.wait()
  finally:stop.set();thread.join()
 check();receipt={'command':cmd,'returncode':code,'wall_seconds':time.monotonic()-t0,'source_vendor_pins_before_after_equal':True,'pins':pins,'peak_abort':aborted,'sampler_errors':errors,'GPU_executed':True};(p/'run-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('TERMINAL',code,flush=True);assert code==0 and not aborted and not errors;log=(p/'gdb.log').read_text();assert 'exited normally'in log and 'PASS QB_sensor_integral'in log;assert log.count('QB_INTEGRAL_CALL index')==8;assert 'QB_FULL phasebefore'in log and 'QB_FULL phaseafter'in log
print('PASS qualification; integral must still meet background/sensitivity gates',flush=True)
