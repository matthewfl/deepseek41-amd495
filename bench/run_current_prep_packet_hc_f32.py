#!/usr/bin/env python3
"""One authorized frozen PREP numerical session; never rebuilds or retries."""
import pathlib,json,hashlib,os,fcntl,subprocess,time
p=pathlib.Path.home()/'.cache/ds41-runs/current-prep-packet-hc-f32-v1'
sha=lambda x:hashlib.sha256(pathlib.Path(x).read_bytes()).hexdigest()
gate=json.loads((p/'compile-gate.json').read_text());plan=json.loads((p/'plan.json').read_text())
pins=dict(plan['source_pins']);pins.update(gate['runtime_pins']);pins[str(p/'fixture')]=gate['binary_sha256']
assert all(sha(x)==h for x,h in pins.items())
assert not (p/'gdb.log').exists(),'No automatic rerun'
env={k:v for k,v in os.environ.items() if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']}
env.update(json.loads((p/'environment.json').read_text())['environment']);env['OMP_NUM_THREADS']='32'
(p/'gdb.commands').write_text('set pagination off\nset print thread-events off\nset auto-solib-add off\ncatch throw\ncommands\nsilent\nbt 16\ncontinue\nend\nrun\nthread apply all bt 12\ninfo sharedlibrary\n')
cmd=['timeout','--kill-after=5s','180s','gdb','--batch','--return-child-result','-x',str(p/'gdb.commands'),'--args',str(p/'fixture')]
(p/'run-plan.json').write_text(json.dumps({'command':cmd,'pins_before':pins,'environment':env,'scope':'twenty PREP calls; no trace or FFN; first meaningful failure stops'},indent=2)+'\n')
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 print('WAIT_LOCK',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);print('LOCKED',flush=True);start=time.monotonic()
 with(p/'gdb.log').open('w')as log:result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
 status={'exit':result.returncode,'wall_seconds':time.monotonic()-start,'pins_after_equal':all(sha(x)==h for x,h in pins.items())}
 (p/'run-result.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status),flush=True)
raise SystemExit(result.returncode)
