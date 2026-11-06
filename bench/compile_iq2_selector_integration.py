#!/usr/bin/env python3
"""One isolated production-TU compile/link. Does not overwrite root build or run GPU."""
from pathlib import Path
import subprocess,json,hashlib,shlex,fcntl,os,time
repo=Path(__file__).resolve().parents[1];root=Path('/home/llm-server/ds41-adaptive-runtime');build=root/'build/server';out=Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1';out.mkdir(exist_ok=False);sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();entry=next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'));cmd=shlex.split(entry['command']);cmd=[x.replace(str(root/'runtime'),str(repo/'runtime')) for x in cmd];cmd[cmd.index('-o')+1]=str(out/'mmb.o');cmd+=['-save-temps=obj'];assert '-DDS41_MMB_IQ2_PREFETCH' in cmd and '-DDS41_MMB_PAIRED_SHORT_A' in cmd
lines=subprocess.check_output(['ninja','-C',str(build),'-t','commands','runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0'],text=True).splitlines();link=shlex.split(next(x for x in lines if ' -shared ' in x and 'libggml-hip.so' in x));assert link[:2]==[':','&&'] and link[-2:]==['&&',':'];link=link[2:-2];link[link.index('-o')+1]=str(out/'libggml-hip.so.0');oldobj=[x for x in link if x.endswith('/ggml-cuda/mmb.cu.o')];assert len(oldobj)==1;link[link.index(oldobj[0])]=str(out/'mmb.o');objects={str(build/x):sha(build/x) for x in link if x.endswith('.o') and x!=str(out/'mmb.o')};src=repo/'runtime/deps/llama.cpp/ggml/src/ggml-cuda';sources={str(src/n):sha(src/n) for n in ['mmb.cu','mmb-ds41-bulk.cuh','mmb-iq2-selector-tables.cuh']};plan={'compile':cmd,'link':link,'cwd':str(build),'sources':sources,'unchanged_link_objects':objects,'GPU_executed':False,'root_build_overwritten':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('artifact',out,flush=True)
with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for f,h in {**sources,**objects}.items():assert sha(f)==h
 with(out/'build.log').open('w') as log:
  results=[]
  for name,command in [('compile',cmd),('link',link)]:
   start=time.monotonic();r=subprocess.run(command,cwd=build,stdout=log,stderr=subprocess.STDOUT,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));results.append({'name':name,'returncode':r.returncode,'elapsed_s':time.monotonic()-start});(out/'build-result.json').write_text(json.dumps(results,indent=2)+'\n');assert r.returncode==0,name
 for f,h in {**sources,**objects}.items():assert sha(f)==h
plan['private_DSO_sha256']=sha(out/'libggml-hip.so.0');(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('Compile+linkterminal0; NO GPU',flush=True)
