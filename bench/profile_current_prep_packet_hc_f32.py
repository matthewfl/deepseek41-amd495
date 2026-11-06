#!/usr/bin/env python3
"""One authorized SDK7.14 API/kernel/marker trace; frozen v4, no rebuild/retry."""
import pathlib,json,hashlib,os,fcntl,subprocess,time
p=pathlib.Path.home()/'.cache/ds41-runs/current-prep-packet-hc-f32-v1';out=p/'trace-v1';out.mkdir(exist_ok=False)
sha=lambda x:hashlib.sha256(pathlib.Path(x).read_bytes()).hexdigest()
pins=json.loads((p/'run-plan.json').read_text())['pins_before']
assert all(sha(x)==h for x,h in pins.items())
sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14'
env={k:v for k,v in os.environ.items() if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']};env.update(json.loads((p/'environment.json').read_text())['environment']);env['LD_LIBRARY_PATH']=str(p/'runtime')+':'+str(sdk/'lib')+':/opt/rocm/lib';env['OMP_NUM_THREADS']='32'
cmd=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 12','-ex','info sharedlibrary','--args','/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--kernel-trace','--marker-trace','--hip-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'sdk'),'--output-file','prep','--',str(p/'fixture')]
(out/'plan.json').write_text(json.dumps({'command':cmd,'environment':env,'pins':pins,'intentional_environment_difference':'SDK lib added to library path only; profiling changes timing'},indent=2)+'\n')
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);print('LOCKED',out,flush=True);start=time.monotonic()
 with(out/'gdb.log').open('w')as log,(out/'stdout-marks.jsonl').open('w')as marks:
  child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,start_new_session=True,cwd=out);print('PROCESS',child.pid,flush=True)
  for line in child.stdout:marks.write(json.dumps({'mono_ns':time.monotonic_ns(),'line':line.rstrip('\n')})+'\n');marks.flush();log.write(line);log.flush()
  code=child.wait()
 receipt={'exit':code,'wall_seconds':time.monotonic()-start,'pins_after_equal':all(sha(x)==h for x,h in pins.items())};(out/'run-result.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
assert code==0 and receipt['pins_after_equal'];log=(out/'gdb.log').read_text();assert 'exited normally'in log and 'ALL_CHECKS_PASS no_FFN packets20'in log
