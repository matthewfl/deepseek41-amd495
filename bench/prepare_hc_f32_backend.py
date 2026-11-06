#!/usr/bin/env python3
"""Host-only backend qualification build; never runs GPU."""
import pathlib,json,hashlib,shutil,subprocess,fcntl,time,os
r=pathlib.Path(__file__).resolve().parents[1];p=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-backend-qualification-v3';p.mkdir(exist_ok=False);rt=p/'runtime';rt.mkdir();prior=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-dot-packet-v3';base=json.load(open(prior/'plan.json'));candidate=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-fusion-backend-v1/candidate';sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
commands=[]
for cmd in base['commands']:
 cmd=[x.replace(str(prior/'fixture.o'),str(p/'fixture.o')).replace(str(prior/'fixture'),str(p/'fixture')).replace(str(prior/'runtime'),str(rt)).replace(str(r/'bench/check_hc_f32_rms_dot_packet.cpp'),str(r/'bench/check_hc_f32_backend.cpp'))for x in cmd if x!=str(prior/'hc_f32_rms_dot.o')]
 commands.append(cmd)
for f in candidate.iterdir():
 if f.name.endswith('.a')or'.so.'in f.name:
  shutil.copyfile(f,rt/f.name)
pins={str(f):sha(f)for f in [r/'bench/check_hc_f32_backend.cpp',*rt.iterdir()]};pins.update({f:h for f,h in base['pins'].items()if '/hc-f32-lt-current/'in f})
plan={'commands':commands,'pins':pins,'weights_dir':base['weights_dir'],'backend_candidate':str(candidate),'scope':'public APIs, distinct OFF OUTPUT and ON graphs; six negative guards; no device build/GPU'};(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('READY',p,flush=True)
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(p/'build.log').open('w')as log:
  for cmd in commands:
   start=time.monotonic();v=subprocess.run(cmd,cwd='/home/llm-server/ds41-adaptive-runtime/build/server',stdout=log,stderr=subprocess.STDOUT,timeout=60,env=dict(os.environ,OMP_NUM_THREADS='32'));print('TERMINAL',v.returncode,'seconds',time.monotonic()-start,flush=True)
   if v.returncode:raise SystemExit(v.returncode)
assert all(sha(f)==h for f,h in pins.items());(p/'compile-gate.json').write_text(json.dumps({'pins_equal':True,'GPU_executed':False,'artifact_pins':{str(f):sha(f)for f in [p/'fixture',p/'fixture.o',*rt.iterdir()]}},indent=2)+'\n');print('HOST COMPILE PASS NO GPU',flush=True)
