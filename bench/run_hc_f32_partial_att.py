#!/usr/bin/env python3
"""One authorized frozen indexer ATT capture. No retry, rebuild or variant."""
import pathlib,json,hashlib,os,fcntl,subprocess,time
p=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-partial-att-v1';plan=json.loads((p/'plan.json').read_text());sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
def check():
 assert all(sha(f)==h for f,h in plan['pins'].items())
 assert all(sha(f)==v['sha256']and str(pathlib.Path(f).resolve())==v['resolved']for f,v in plan['tool_pins'].items())
check();assert not (p/'gdb.log').exists(),'No automatic retry'
env=os.environ.copy()
for k in plan['unset_environment']:env.pop(k,None)
env.update(plan['environment'])
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);check();print('LOCKED',p,flush=True);start=time.monotonic()
 with(p/'gdb.log').open('w')as log:child=subprocess.Popen(plan['command_after_review'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=plan['cwd']);print('PROCESS',child.pid,flush=True);code=child.wait()
 check();result={'exit':code,'wall_seconds':time.monotonic()-start,'pins_before_after_equal':True,'timeout_seconds':120};(p/'run-result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
raise SystemExit(code)
