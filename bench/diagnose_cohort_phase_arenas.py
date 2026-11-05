import pathlib,subprocess,shlex,shutil,json,os,time
root=pathlib.Path('/home/llm-server/ds41-cohort4096-sizing');main=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');build=main/'build/server';out=pathlib.Path('/home/llm-server/.cache/ds41-runs/cohort-arena-2048-4096');out.mkdir(exist_ok=True)
lines=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-prefill-owner-sizing'],text=True).splitlines()
common=subprocess.check_output(['ninja','-C',str(build),'-t','commands','luce_common'],text=True).splitlines()
def compile(line,name):
 c=shlex.split(line)
 for f in ['-MT','-MF']:
  if f in c:i=c.index(f);del c[i:i+2]
 if '-MD' in c:c.remove('-MD')
 c=[x.replace(str(main),str(root)) if x.startswith('-I') or x.endswith('.cpp') else x for x in c];c[c.index('-o')+1]=str(out/name)
 with (out/(name+'.log')).open('w') as log:subprocess.run(c,cwd=build,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
compile(next(x for x in common if x.endswith('/startup_execution_working_set.cpp') and ' -c ' in x),'startup_execution_working_set.cpp.o')
shutil.copy2(build/'runtime/libluce_common.a',out/'libluce_common.a');subprocess.run(['ar','r',str(out/'libluce_common.a'),str(out/'startup_execution_working_set.cpp.o')],check=True)
compile(next(x for x in lines if x.endswith('/check_prefill_owners.cpp') and ' -c ' in x),'check_prefill_owners.cpp.o')
c=shlex.split(lines[-1][5:-5]);c[c.index(next(x for x in c if x.endswith('/check_prefill_owners.cpp.o')))]=str(out/'check_prefill_owners.cpp.o');c[c.index('runtime/libluce_common.a')]=str(out/'libluce_common.a');c[c.index('-o')+1]=str(out/'fixture');c=[x for x in c if not x.startswith('-Wl,--dependency-file=')]
subprocess.run(c,cwd=build,check=True,timeout=60)
config=json.loads((main/'docs/evidence/four-stream-prefill/ar-envelope-environment.json').read_text());env=dict(os.environ);env.update(config)
receipt=json.loads(pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1600/ar-chunk512-profile-v2/launch-receipt.json').read_text());model=next(x for x in receipt['command'] if x.endswith('/model.gguf'))
for cap in [2048,4096]:
 start=time.monotonic();print('RUN',cap,flush=True)
 with (out/f'proof-{cap}.log').open('w') as log:subprocess.run([str(out/'fixture'),model,str(main/'state/checkpoint.sqlite'),'--four-cohort-endpoint',str(cap)],cwd=main,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
 print('DONE',cap,'seconds',time.monotonic()-start,flush=True);print((out/f'proof-{cap}.log').read_text()[-1700:],flush=True)
