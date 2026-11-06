#!/usr/bin/env python3
import pathlib,json,subprocess,shlex,shutil,hashlib
root=pathlib.Path(__file__).resolve().parents[1];main=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');build=main/'build/server';out=pathlib.Path('/home/llm-server/.cache/ds41-runs/raw-ring-stager-qualification');out.mkdir(exist_ok=True)
entries=json.loads((build/'compile_commands.json').read_text());records=[]
for target,source in [('ds41-prefill-owner-sizing','check_prefill_owners.cpp'),('ds41-gpu-stager_executor','prefill/check_stager_executor.cpp')]:
 e=next(x for x in entries if x['file'].endswith('/'+source));cmd=shlex.split(e['command']);old=cmd[cmd.index('-o')+1];obj=out/(target+'.o');cmd[cmd.index('-o')+1]=str(obj);cmd=[x.replace(str(main)+'/',str(root)+'/')for x in cmd]
 with(out/(target+'-compile.log')).open('w')as f:subprocess.run(cmd,cwd=e['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
 line=subprocess.check_output(['ninja','-C',str(build),'-t','commands',target],text=True).strip().splitlines()[-1];assert line.startswith(': && ')and line.endswith(' && :');link=shlex.split(line[5:-5]);link[link.index(old)]=str(obj);link[link.index('-o')+1]=str(out/target)
 for i,x in enumerate(link):
  if x.endswith('libluce_common.a'):
   src=pathlib.Path(x);src=src if src.is_absolute()else build/src;dst=out/'libluce_common.a'
   if not dst.exists():shutil.copyfile(src,dst)
   link[i]=str(dst)
 with(out/(target+'-link.log')).open('w')as f:subprocess.run(link,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
 records.append({'target':target,'compile':cmd,'link':link,'sha256':hashlib.sha256((out/target).read_bytes()).hexdigest()});(out/'build.json').write_text(json.dumps(records,indent=2)+'\n')
print('private qualification binaries ready')
