#!/usr/bin/env python3
"""Compile isolated cohort telemetry qualification; never run GPU or mutate root build."""
import pathlib,json,shlex,hashlib,subprocess,shutil,fcntl,os,time
r=pathlib.Path(__file__).resolve().parents[1];b=r/'build/server';out=pathlib.Path.home()/'.cache/ds41-runs/cohort-prepare-timing-v1';out.mkdir(exist_ok=False);rt=out/'runtime';rt.mkdir();sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
commands=json.loads((b/'compile_commands.json').read_text());source=r/'runtime/src/deepseek4/adaptive_prefill_stager.cpp';header=source.with_suffix('.h');fixture=r/'tests/runtime/prefill/check_stager_executor.cpp'
def compile_for(path,dest):
 c=next(x for x in commands if x['file']==str(path));cmd=shlex.split(c['command']);old=cmd[cmd.index('-o')+1];cmd[cmd.index('-o')+1]=str(dest);return cmd,old
cc,oldstager=compile_for(source,out/'adaptive_prefill_stager.cpp.o');fc,oldfixture=compile_for(fixture,out/'fixture.o')
line=subprocess.check_output(['ninja','-C',str(b),'-t','commands','ds41-gpu-stager_executor'],text=True).strip().splitlines()[-1];assert line.startswith(': && ')and line.endswith(' && :');link=shlex.split(line[5:-5]);link[link.index('-o')+1]=str(out/'fixture');link[link.index(oldfixture)]=str(out/'fixture.o');pins={str(p):sha(p)for p in [source,header,fixture,r/'runtime/src/deepseek4/deepseek4_graph.cpp']}
for i,x in enumerate(link):
 if x.endswith('.a')or '.so.'in x:
  src=pathlib.Path(x);src=src if src.is_absolute()else b/src
  if str(src).startswith(str(b)):
   dest=rt/src.name;shutil.copyfile(src,dest);link[i]=str(dest);pins[str(src)]=sha(src)
   if '.so.'in dest.name:
    alias=rt/(dest.name.split('.so.')[0]+'.so.0');
    if alias!=dest:alias.symlink_to(dest.name)
common=rt/'libluce_common.a';plan={'HEAD':subprocess.check_output(['git','-C',str(r),'rev-parse','HEAD'],text=True).strip(),'commands':[cc,['ar','r',str(common),str(out/'adaptive_prefill_stager.cpp.o')],fc,link],'baseline_pins':pins,'scope':'host-only stager TU+maintained fixture, private common archive and copied4GGML DSOs; no GPU'};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('READY',out,flush=True)
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with(out/'build.log').open('w')as log:
  for cmd in plan['commands']:
   t=time.monotonic();subprocess.run(cmd,cwd=b,stdout=log,stderr=subprocess.STDOUT,timeout=180,check=True,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));print('DONE',cmd[0],round(time.monotonic()-t,3),flush=True)
assert all(sha(p)==h for p,h in pins.items());gate={'root_pins_unchanged':True,'GPU_executed':False,'private_pins':{str(p):sha(p)for p in [out/'fixture',out/'adaptive_prefill_stager.cpp.o',out/'fixture.o',*rt.iterdir()]if p.is_file()},'baseline_pins':pins};(out/'compile-gate.json').write_text(json.dumps(gate,indent=2)+'\n');print('COMPILE PASS NO GPU',flush=True)
