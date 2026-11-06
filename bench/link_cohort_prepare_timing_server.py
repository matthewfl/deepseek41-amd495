#!/usr/bin/env python3
"""Relink isolated server against qualified private common; no root mutations/GPU."""
import pathlib,json,hashlib,subprocess,shlex,fcntl,shutil
r=pathlib.Path(__file__).resolve().parents[1];b=r/'build/server';p=pathlib.Path.home()/'.cache/ds41-runs/cohort-prepare-timing-v1';sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();gate=json.loads((p/'compile-gate.json').read_text())
for f,h in gate['baseline_pins'].items():assert sha(f)==h
for f,h in gate['private_pins'].items():assert sha(f)==h
line=subprocess.check_output(['ninja','-C',str(b),'-t','commands','ds41-server'],text=True).strip().splitlines()[-1];assert line.startswith(': && ');cmd=shlex.split(line[5:].split(' && ')[0]);cmd[cmd.index('-o')+1]=str(p/'ds41-server');pins={}
for i,x in enumerate(cmd):
 if x.endswith('.o')or x.endswith('.a')or '.so.'in x:
  src=pathlib.Path(x);src=src if src.is_absolute()else b/src
  if not src.is_file():continue
  pins[str(src)]=sha(src)
  if str(src).startswith(str(b))and not x.endswith('.o'):
   dest=p/'runtime'/src.name
   if not dest.exists():shutil.copyfile(src,dest)
   cmd[i]=str(dest)
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with(p/'server-link.log').open('w')as log:subprocess.run(cmd,cwd=b,stdout=log,stderr=subprocess.STDOUT,timeout=60,check=True)
assert all(sha(f)==h for f,h in pins.items());receipt={'command':cmd,'baseline_pins_unchanged':True,'baseline_pins':pins,'server_sha256':sha(p/'ds41-server'),'GPU_executed':False};(p/'server-link-gate.json').write_text(json.dumps(receipt,indent=2)+'\n');print('SERVER RELINK PASS NO GPU')
