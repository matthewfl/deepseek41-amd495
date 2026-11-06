import pathlib,subprocess,shlex,shutil,json,hashlib,os,time
p=pathlib.Path(__file__).parent;repo=pathlib.Path('/home/llm-server/ds41-indexer-direct-topk');main=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');build=main/'build/server'
cmds=subprocess.check_output(['ninja','-t','commands','ds41-gpu-stager_executor'],cwd=build,text=True).splitlines();compile0=shlex.split(next(x for x in cmds if '-c '+str(main/'tests/runtime/prefill/check_stager_executor.cpp') in x));link0=shlex.split(cmds[-1].removeprefix(': && ').removesuffix(' && :'))
(p/'baseline/deepseek4').mkdir(parents=True,exist_ok=True);(p/'baseline/deepseek4/deepseek4_graph.cpp').write_bytes(subprocess.check_output(['git','show','58dacfba:runtime/src/deepseek4/deepseek4_graph.cpp'],cwd=repo))
libs=p/'runtime';libs.mkdir(exist_ok=True)
for f in ['runtime/libluce_common.a','libds41_quantization.a','libds41_roctx.a','libds41_checkpoint.a']:
 shutil.copy2(build/f,p/pathlib.Path(f).name)
for name in ['libggml.so.0','libggml-base.so.0','libggml-cpu.so.0','libggml-hip.so.0']:
 source=build/('runtime/deps/llama.cpp/ggml/src/'+('ggml-hip/' if name=='libggml-hip.so.0' else '')+name);shutil.copy2(source,libs/name)
commands={}
for arm in ['baseline','candidate']:
 c=[x.replace(str(main),str(repo)) for x in compile0]
 c[c.index('-o')+1]=str(p/(arm+'.o'))
 for flag in ['-MD','-MT','-MF']:
  if flag in c:
   i=c.index(flag);del c[i:i+(1 if flag=='-MD' else 2)]
 if arm=='baseline':c[1:1]=['-I'+str(p/'baseline')]
 commands[arm+'_compile']=c
 if not (p/(arm+'.o')).exists():
  with (p/(arm+'-compile.log')).open('w')as log:subprocess.run(c,cwd=build,stdout=log,stderr=subprocess.STDOUT,timeout=180,check=True)
 link=[]
 for x in link0:
  if x.endswith('check_stager_executor.cpp.o'):x=str(p/(arm+'.o'))
  elif x=='ds41-gpu-stager_executor':x=str(p/(arm+'-stager'))
  elif x.startswith('-Wl,-rpath,'):x='-Wl,-rpath,'+str(libs)
  elif x.endswith('.a') and (build/x).exists():x=str(p/pathlib.Path(x).name) if (p/pathlib.Path(x).name).exists() else str(build/x)
  elif 'libggml' in x and '.so' in x:x=str(libs/(pathlib.Path(x).name.split('.so')[0]+'.so.0'))
  link.append(x)
 commands[arm+'_link']=link
 with (p/(arm+'-link.log')).open('w')as log:subprocess.run(link,cwd=build,stdout=log,stderr=subprocess.STDOUT,timeout=45,check=True)
(p/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
base=json.load(open('/home/llm-server/.cache/ds41-runs/raw-ring-stager-qualification/ratio1-0-env.json'));base={k:v for k,v in base.items()if k.startswith(('LUCE_','GGML_','DS41_'))};base.update({'DS41_COHORT_FIXTURE':'1','DS41_COHORT_ROWS':'2048','LUCE_DS41_HC_SAME_CALL_BOUNDARY':'0','LUCE_DS41_RAW_RING_TAIL_SPANS':'1','LD_LIBRARY_PATH':str(libs)+':/opt/rocm/lib'});base.pop('DS41_HC_STAGER_CONTROL',None)
results=[]
for arm in ['baseline','candidate']:
 env=os.environ|base|{'DS41_COHORT_STATE_DUMP':str(p/(arm+'.bin'))};(p/(arm+'-env.json')).write_text(json.dumps({k:v for k,v in env.items()if k in base or k=='DS41_COHORT_STATE_DUMP'},indent=2)+'\n')
 command=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(p/(arm+'-stager')),'2','3'];t=time.monotonic()
 with (p/(arm+'-gdb.log')).open('w')as log:r=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=90)
 result={'arm':arm,'returncode':r.returncode,'seconds':time.monotonic()-t};f=p/(arm+'.bin')
 if f.exists():result.update(bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
 results.append(result);(p/'results.json').write_text(json.dumps(results,indent=2)+'\n')
 if r.returncode:raise RuntimeError(result)
assert results[0]['sha256']==results[1]['sha256'],results
print('PASS current-archive maintained ratio2/hot3/rows512 paired stager, complete state dumps byte-identical',flush=True)
