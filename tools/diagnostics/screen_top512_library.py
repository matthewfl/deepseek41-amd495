import pathlib,json,shlex,subprocess,os
root=pathlib.Path(os.environ.get('DS41_NATIVE_ROOT','/home/llm-server/ds41-adaptive-runtime'));build=root/'build/server';own=pathlib.Path(__file__).resolve().parents[2];out=own/'build/top512';out.mkdir(parents=True,exist_ok=True)
c=next(x['command'] for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('check_eager_replay.cu'));args=shlex.split(c);args[args.index('-o')+1]=str(out/'fixture.o');args[-1]=str(own/'tests/runtime/screen_top512_library.cu')
with (out/'build.log').open('w') as f:
 subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
 line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-gpu-eager-replay'],text=True).splitlines()[-1];args=shlex.split(line)[2:-2];args[args.index('CMakeFiles/ds41-gpu-eager-replay.dir/tests/runtime/check_eager_replay.cu.o')]=str(out/'fixture.o');args[args.index('-o')+1]=str(out/'fixture');subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
with (out/'run.log').open('w') as f:subprocess.run([str(out/'fixture')],env=dict(os.environ),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
print((out/'run.log').read_text())
