#!/usr/bin/env python3
"""Host-only private normal-generation owner-freeze driver + CPU token preparation."""
import pathlib,json,hashlib,shutil,fcntl,subprocess,os,time
r=pathlib.Path(__file__).resolve().parents[1];h=pathlib.Path.home()/'.cache/ds41-runs';out=h/'hc-model-quality-v3';out.mkdir(exist_ok=False);rt=out/'runtime';rt.mkdir();old=h/'hc-f32-backend-qualification-v3';base=json.load(open(old/'plan.json'));sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();commands=[]
for f in (old/'runtime').iterdir():
 src=h/'hc-f32-rms-fusion-selector-composed-v1/libggml-hip.so.0.9.11'if f.name.startswith('libggml-hip')else f
 shutil.copyfile(src,rt/f.name)
for cmd in base['commands']:
 cmd=[x.replace(str(old/'fixture.o'),str(out/'fixture.o')).replace(str(old/'fixture'),str(out/'driver')).replace(str(old/'runtime'),str(rt)).replace(str(r/'bench/check_hc_f32_backend.cpp'),str(r/'bench/check_hc_model_quality.cpp'))for x in cmd]
 if '-c'in cmd:cmd.insert(1,'-fno-access-control')
 commands.append(cmd)
launch=json.load(open('/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1/launch-receipt.json'));model=next(x for x in launch['command']if x.endswith('/model.gguf'));env=launch['environment'].copy();env.update(LD_LIBRARY_PATH=str(rt)+':/opt/rocm/lib',LUCE_DS4_SPEC='0',LUCE_DS41_CAPTURE_SAMPLES='0',OMP_NUM_THREADS='32');pins={str(f):sha(f)for f in [r/'bench/check_hc_model_quality.cpp',*rt.iterdir(),r/'runtime/src/deepseek4/deepseek4_backend.h',r/'runtime/src/deepseek4/quality_forced_decode.h',r/'runtime/src/server/tokenizer.cpp',r/'runtime/src/server/chat_template.cpp']};plan={'commands':commands,'pins':pins,'model':model,'environment':env,'test_only_host_flag':'-fno-access-control; no runtime API or code changes','GPU_executed':False,'prepare_command':[str(out/'driver'),'--prepare',model,str(out/'prompts.json')],'run_command_template':[str(out/'driver'),'--run',str(out/'prompts.json'),'<fresh arm output>'],'numerical_policy':{'mean_KL':1e-4,'max_KL':1e-3,'mean_TV':.002,'max_TV':.01,'mean_NLL_increase':.002,'max_NLL_increase':.02,'max_reference_winner_rank':2,'changed_top1_max_reference_margin':.01,'scope':'root predeclared conservative32position localscreen, not general semanticquality/productionpermission'}};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('READY',out,flush=True)
with(h.parent/'ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(out/'build.log').open('w')as log:
  for cmd in commands:
   t=time.monotonic();v=subprocess.run(cmd,cwd='/home/llm-server/ds41-adaptive-runtime/build/server',stdout=log,stderr=subprocess.STDOUT,timeout=60,env=dict(os.environ,OMP_NUM_THREADS='32'));print('TERMINAL',v.returncode,time.monotonic()-t,flush=True)
   if v.returncode:raise SystemExit(v.returncode)
assert all(sha(f)==z for f,z in pins.items());(out/'compile-gate.json').write_text(json.dumps({'pins_equal':True,'binary_sha256':sha(out/'driver'),'GPU_executed':False},indent=2)+'\n')
# --prepare only loads tokenizer metadata; it never constructs/initializes backend.
v=subprocess.run(plan['prepare_command'],env={**os.environ,**env},stdout=(out/'CPU-prepare.log').open('w'),stderr=subprocess.STDOUT,timeout=60);print('CPU_PREPARE',v.returncode,flush=True);assert v.returncode==0
print('READYCOMMAND',plan['run_command_template'],'NO GPU',flush=True)
