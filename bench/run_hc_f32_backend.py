#!/usr/bin/env python3
"""One authorized bounded F32 HC run; immutable device geometry/no retry."""
import pathlib,json,hashlib,subprocess,fcntl,os,time
p=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-backend-qualification-v1';plan=json.load(open(p/'plan.json'));gate=json.load(open(p/'compile-gate.json'));sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();pins={**plan['pins'],**gate['artifact_pins']};assert all(sha(f)==h for f,h in pins.items());assert not(p/'gdb.log').exists()
env={k:v for k,v in os.environ.items()if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']};env.update(json.load(open(pathlib.Path.home()/'.cache/ds41-runs/current-prep-packet-v4/environment.json'))['environment']);env['LD_LIBRARY_PATH']=str(p/'runtime')+':/opt/rocm/lib';env['DS41_HC_F32_BACKEND_RUN']='1';env['LUCE_DS41_HC_F32_RMS_DOT']='1';env['OMP_NUM_THREADS']='32';env['OPENBLAS_NUM_THREADS']='32'
(p/'gdb.commands').write_text('set pagination off\nset print thread-events off\nset auto-solib-add off\ncatch throw\ncommands\nsilent\nbt 16\ncontinue\nend\nrun\nthread apply all bt 12\ninfo sharedlibrary\n')
cmd=['timeout','--kill-after=5s','180s','gdb','--batch','--return-child-result','-x',str(p/'gdb.commands'),'--args',str(p/'fixture'),plan['weights_dir']];(p/'run-plan.json').write_text(json.dumps({'command':cmd,'environment':env,'pins':pins},indent=2)+'\n')
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);print('LOCKED',flush=True);start=time.monotonic()
 with(p/'gdb.log').open('w')as log:child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=p);print('PROCESS',child.pid,flush=True);code=child.wait()
 result={'exit':code,'wall_seconds':time.monotonic()-start,'pins_before_after_equal':all(sha(f)==h for f,h in pins.items())};(p/'run-result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
raise SystemExit(code)
