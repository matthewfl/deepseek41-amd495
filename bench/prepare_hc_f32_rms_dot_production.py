#!/usr/bin/env python3
"""One isolated F32 HC geometry source/compile gate; never executes GPU."""
import pathlib,json,subprocess,shlex,hashlib,shutil,fcntl,os,time
r=pathlib.Path(__file__).resolve().parents[1];root=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');b=root/'build/server';old=pathlib.Path.home()/'.cache/ds41-runs/current-prep-packet-v4';out=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-dot-production-v5';out.mkdir(exist_ok=False);rt=out/'runtime';rt.mkdir();sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
source=r/'bench/hc_f32_rms_dot.cu';host=r/'bench/check_hc_f32_rms_dot_production.cpp';fixture=root/'tests/runtime/prefill/check_stager_executor.cpp';entry=next(x for x in json.load(open(b/'compile_commands.json'))if x['file']==str(fixture));fc=shlex.split(entry['command']);oldobj=fc[fc.index('-o')+1];fc[fc.index('-o')+1]=str(out/'fixture.o');fc[fc.index('-c')+1]=str(host);fc=[x.replace(str(root/'runtime'),str(r/'runtime'))for x in fc]
line=subprocess.check_output(['ninja','-C',str(b),'-t','commands','ds41-gpu-stager_executor'],text=True).strip().splitlines()[-1];link=shlex.split(line[5:-5]);link[link.index(oldobj)]=str(out/'fixture.o');link[link.index('-o')+1]=str(out/'fixture');link.append(str(out/'hc_f32_rms_dot.o'))
pins={str(x):sha(x)for x in [source,host,r/'runtime/src/deepseek4/deepseek4_graph.cpp']}
for i,x in enumerate(link):
 if x.endswith('.a')or'.so.'in x:
  f=pathlib.Path(x);f=f if f.is_absolute()else b/f
  if str(f).startswith(str(b)):
   f=old/'runtime'/f.name;assert f.is_file();dest=rt/f.name;shutil.copyfile(f,dest);link[i]=str(dest);pins[str(f)]=sha(f)
   if '.so.'in dest.name:
    alias=rt/(dest.name.split('.so.')[0]+'.so.0')
    if alias!=dest:alias.symlink_to(dest.name)
weights=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-lt-current';proof=json.load(open(weights/'weights.json'))
for x in proof['tensors']:
 f=weights/x['name'].split('blk.0.')[-1];assert sha(f)==x['sha256'];pins[str(f)]=sha(f)
cc=['/opt/rocm/llvm/bin/clang++','-O3','-std=c++17','--offload-arch=gfx1151','-fPIC','--save-temps','-x','hip','-c',str(source),'-o',str(out/'hc_f32_rms_dot.o')]
prior=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-dot-v2'
assert sha(source)==json.load(open(prior/'plan.json'))['pins'][str(source)]
for f in prior.glob('hc_f32_rms_dot*'):
 if f.is_file():shutil.copyfile(f,out/f.name)
assert sha(out/'hc_f32_rms_dot.o')==sha(prior/'hc_f32_rms_dot.o')
plan={'commands':[fc,link],'reused_device_object_sha256':sha(out/'hc_f32_rms_dot.o'),'pins':pins,'weights_dir':str(weights),'scope':'ONE T8/256threads/splitK8 F32 prototype; compile only; no GPU','geometry':{'tokens_per_CTA':8,'threads':256,'splitK':8,'LDS_expected':8192,'partials_bytes':1638400,'X_logical_bytes':167772160,'W_logical_bytes':503316480,'X_LDS_read_bytes':1342177280,'stages':10,'publication_retire_barriers':20}}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('READY',out,flush=True)
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(out/'build.log').open('w')as log:
  for cmd in plan['commands']:
   start=time.monotonic();v=subprocess.run(cmd,cwd=out if cmd==cc else b,stdout=log,stderr=subprocess.STDOUT,timeout=180,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));print('TERMINAL',v.returncode,'seconds',time.monotonic()-start,flush=True)
   if v.returncode:raise SystemExit(v.returncode)
assert all(sha(f)==h for f,h in pins.items());(out/'compile-gate.json').write_text(json.dumps({'source_runtime_weight_pins_equal':True,'binary_sha256':sha(out/'fixture'),'GPU_executed':False,'artifact_pins':{str(f):sha(f)for f in [out/'fixture',out/'hc_f32_rms_dot.o',out/'fixture.o',*rt.iterdir()]if f.is_file()}},indent=2)+'\n');print('COMPILE PASS NO GPU',flush=True)
