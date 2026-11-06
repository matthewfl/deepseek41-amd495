#!/usr/bin/env python3
"""Mechanical host-only reuse of reviewed frozen module runner; no GPU."""
from pathlib import Path
import json,shutil,hashlib,subprocess,fcntl
cache=Path.home()/'.cache/ds41-runs';old=cache/'iq2-routed-local-barrier-host-v2';device=cache/'iq2-wtm16-regpipe-compile-v1';out=cache/'iq2-wtm16-regpipe-host-v1';out.mkdir(exist_ok=False);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();p=json.loads((old/'plan.json').read_text());assert sha(old/'fixture.cpp')==p['source_sha256'];gate=json.loads((device/'compile-gate.json').read_text());assert gate['status'].startswith('PASS')
for n in ['reference.hsaco']:assert sha(old/n)==p['device_modules'][str(old/n)];shutil.copy2(old/n,out/n)
shutil.copy2(device/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.out',out/'production.hsaco');h=(old/'fixture.cpp').read_text();changes={str(old):str(out),p['compile_gate']['candidate_name']:gate['candidate_name'],'local_gu':'regpipe_gu','local_barrier_selector':'wtm16_regpipe_selector','cached/localbarrier':'cached/wtm16regpipe'}
for a,b in changes.items():h=h.replace(a,b)
oldlaunch='hipModuleLaunchKernel(fn,grid.x,grid.y,grid.z,256,1,1';newlaunch='hipModuleLaunchKernel(fn,grid.x,grid.y,grid.z,(fn==regpipe_gu?512:256),1,1';assert h.count(oldlaunch)==1;h=h.replace(oldlaunch,newlaunch)
r=h.replace(newlaunch,oldlaunch)
for a,b in reversed(list(changes.items())):r=r.replace(b,a)
assert r==(old/'fixture.cpp').read_text();(out/'fixture.cpp').write_text(h)
for f,expected in p['DSO_hashes'].items():assert sha(f)==expected;shutil.copy2(f,out/Path(f).name)
cmd=[x.replace(str(old),str(out)) for x in p['host_compile']];plan={'host_compile':cmd,'source_sha256':sha(out/'fixture.cpp'),'device_modules':{str(out/n):sha(out/n) for n in ['reference.hsaco','production.hsaco']},'DSO_hashes':{str(out/Path(f).name):sha(out/Path(f).name) for f in p['DSO_hashes']},'compile_gate':gate,'mechanical_reverse_projection_reviewed_local_host_exact_except_candidate_block512':True,'launch_block_baseline_raw_reference':256,'launch_block_candidate':512,'GPU_executed':False,'timing':p['timing']};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out,flush=True)
with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(out/'host-build.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=60,check=True)
plan['binary_sha256']=sha(out/'fixture');(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('HOSTONLY terminal0; no GPU',flush=True)
