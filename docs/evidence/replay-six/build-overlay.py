import pathlib,json,shlex,subprocess,concurrent.futures
root=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');build=root/'build/server';own=pathlib.Path('/home/llm-server/.cache/ds41-worktrees/ffn17-replay6');out=own/'build/replay6';out.mkdir(parents=True,exist_ok=True)
entries=json.loads((build/'compile_commands.json').read_text())
def remap(a):return a.replace(str(build),'__ROOT_BUILD__').replace(str(root),str(own)).replace('__ROOT_BUILD__',str(build))
def compile(suffix,obj):
 e=next(x for x in entries if x['file'].endswith('/'+suffix));args=[remap(a) for a in shlex.split(e['command'])];args[args.index('-o')+1]=str(out/obj)
 with (out/(obj+'.log')).open('w') as f:subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('compiled',suffix,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2)as p:list(p.map(lambda a:compile(*a),[('check_eager_replay.cu','fixture.o')]))
lines=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ggml-hip'],text=True).splitlines();line=next(x for x in lines if ' -shared 'in x and 'libggml-hip.so' in x)
a=shlex.split(line)[2:-2];a=[str(out/'backend.o') if x.endswith('/ggml-cuda.cu.o') else x for x in a];a[a.index('-o')+1]=str(out/'libggml-hip.so.0.9.11')
with(out/'link.log').open('w')as f:subprocess.run(a,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
for name in ['libggml-hip.so.0','libggml-hip.so']:
 p=out/name
 if p.is_symlink():p.unlink()
 p.symlink_to('libggml-hip.so.0.9.11')
fixture_lines=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-gpu-eager-replay'],text=True).splitlines();fixture_link=next(x for x in fixture_lines if ' -o ds41-gpu-eager-replay ' in x);a=shlex.split(fixture_link)[2:-2];a=[str(out/'fixture.o') if x.endswith('/check_eager_replay.cu.o') else str(out/'libggml-hip.so') if '/libggml-hip.so' in x else x for x in a];a[a.index('-o')+1]=str(out/'fixture')
with(out/'fixture-link.log').open('w')as f:subprocess.run(a,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
print('linked overlay fixture',flush=True)
