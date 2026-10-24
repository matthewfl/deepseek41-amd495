#!/usr/bin/env python3
"""Isolated overlay; caller must hold the shared GPU/build lock."""
import pathlib,json,shlex,subprocess,concurrent.futures,os
root=pathlib.Path(os.environ.get('DS41_NATIVE_ROOT','/home/llm-server/ds41-adaptive-runtime'));build=root/'build/server';own=pathlib.Path(__file__).resolve().parents[3];out=own/'build/prefix';out.mkdir(parents=True,exist_ok=True)
entries=json.loads((build/'compile_commands.json').read_text())
def remap(a):return a.replace(str(build),'__ROOT_BUILD__').replace(str(root),str(own)).replace('__ROOT_BUILD__',str(build))
def compile(suffix,obj):
 e=next(x for x in entries if x['file'].endswith('/'+suffix));args=[remap(a) for a in shlex.split(e['command'])];args[args.index('-o')+1]=str(out/obj)
 with (out/(obj+'.log')).open('w') as f:subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('compiled',suffix,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2)as p:list(p.map(lambda a:compile(*a),[('ggml-cuda.cu','backend.o'),('check_paged_mtp_target.cpp','fixture.o')]))
lines=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ggml-hip'],text=True).splitlines();line=next(x for x in lines if ' -shared 'in x and 'libggml-hip.so' in x)
a=shlex.split(line)[2:-2];a=[str(out/'backend.o') if x.endswith('/ggml-cuda.cu.o') else x for x in a];a[a.index('-o')+1]=str(out/'libggml-hip.so.0.9.11')
with(out/'link.log').open('w')as f:subprocess.run(a,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
for name in ['libggml-hip.so.0','libggml-hip.so']:
 p=out/name
 if p.is_symlink():p.unlink()
 p.symlink_to('libggml-hip.so.0.9.11')
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-gpu-paged-mtp-target'],text=True).splitlines()[-1];a=shlex.split(line)[2:-2];a=[str(out/'fixture.o') if x.endswith('/check_paged_mtp_target.cpp.o') else str(out/'libggml-hip.so') if '/libggml-hip.so' in x else x for x in a];a[a.index('-o')+1]=str(out/'fixture')
with(out/'fixture-link.log').open('w')as f:subprocess.run(a,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
print('linked overlay fixture',flush=True)
