#!/usr/bin/env python3
"""Host-only build of the current PREP diagnostic. Never executes its binary."""
import pathlib, json, shlex, hashlib, subprocess, shutil, fcntl, os, time
root = pathlib.Path('/home/llm-server/ds41-adaptive-runtime')
private = pathlib.Path(__file__).resolve().parents[1]
build = root/'build/server'
out = pathlib.Path.home()/'.cache/ds41-runs/current-prep-packet-hc-f32-v1'
out.mkdir(exist_ok=False)
runtime = out/'runtime'; runtime.mkdir()
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
source = private/'bench/current_prep_packet_hc_f32.cpp'
original = root/'tests/runtime/prefill/check_stager_executor.cpp'
entry = next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file']==str(original))
compile = shlex.split(entry['command'])
oldobject = compile[compile.index('-o')+1]
compile[compile.index('-o')+1] = str(out/'fixture.o')
compile[compile.index('-c')+1] = str(source)
# The graph implementation is included from the isolated source tree.
compile = [x.replace(str(root/'runtime'),str(private/'runtime')) for x in compile]
line = subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-gpu-stager_executor'],text=True).strip().splitlines()[-1]
assert line.startswith(': && ') and line.endswith(' && :')
link = shlex.split(line[5:-5]);link[link.index(oldobject)]=str(out/'fixture.o');link[link.index('-o')+1]=str(out/'fixture')
pins = {str(p):sha(p) for p in [source,private/'runtime/src/deepseek4/deepseek4_graph.cpp',root/'docs/evidence/current-prep-checkpoint-metadata/metadata.json',root/'docs/evidence/prefill-dot-budget/descriptors.json']}
for i,x in enumerate(link):
 if x.endswith('.a') or '.so.' in x:
  p=pathlib.Path(x);p=p if p.is_absolute() else build/p
  if str(p).startswith(str(build)):
   p=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-fusion-backend-v1/candidate'/p.name;assert p.is_file();dest=runtime/p.name;shutil.copyfile(p,dest);link[i]=str(dest);pins[str(p)]=sha(p)
   if '.so.' in dest.name:
    alias=runtime/(dest.name.split('.so.')[0]+'.so.0')
    if alias!=dest:alias.symlink_to(dest.name)
receipt=json.loads((pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1/launch-receipt.json')).read_text())
env=receipt['environment'];removed={k:v for k,v in env.items() if any(s in k for s in ['CHECKPOINT','SIDECAR','CATALOG','HOT_INDEX'])}
env={k:v for k,v in env.items() if k not in removed};env['LD_LIBRARY_PATH']=str(runtime)+':/opt/rocm/lib';env['DS41_PREP_PACKET_ALLOW_GPU']='1';env['LUCE_DS41_HC_F32_RMS_DOT']='1'
(out/'environment.json').write_text(json.dumps({'environment':env,'intentional_removed_model_paths':removed,'fixture_scope':'synthetic payload, six experts, PREP only; no model loading'},indent=2)+'\n')
plan={'private_HEAD':subprocess.check_output(['git','-C',str(private),'rev-parse','HEAD'],text=True).strip(),'commands':[compile,link],'source_pins':pins,'GPU_executed':False}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('READY',out,flush=True)
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with (out/'build.log').open('w') as log:
  for command in plan['commands']:
   start=time.monotonic();result=subprocess.run(command,cwd=build,stdout=log,stderr=subprocess.STDOUT,timeout=180,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'))
   print('TERMINAL',result.returncode,'seconds',time.monotonic()-start,flush=True)
   if result.returncode:raise SystemExit(result.returncode)
assert all(sha(p)==h for p,h in pins.items())
(out/'compile-gate.json').write_text(json.dumps({'GPU_executed':False,'source_pins_unchanged':True,'binary_sha256':sha(out/'fixture'),'runtime_pins':{str(p):sha(p) for p in runtime.iterdir() if p.is_file()}},indent=2)+'\n')
print('HOST COMPILE PASS; NO GPU',flush=True)
