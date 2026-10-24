import pathlib,json,shlex,subprocess,os
root=pathlib.Path(os.environ.get('DS41_NATIVE_ROOT','/home/llm-server/ds41-adaptive-runtime'));build=root/'build/server';own=pathlib.Path(__file__).resolve().parents[2];out=pathlib.Path(os.environ.get('DS41_MTP_SCREEN_OUTPUT',str(own/'build/mtp-block')));out.mkdir(parents=True,exist_ok=True)
c=next(x['command'] for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('check_eager_replay.cu'));args=shlex.split(c);args.insert(1,'-I'+str(root/'tools'));args[args.index('-o')+1]=str(out/'fixture.o');args[-1]=str(own/'tests/runtime/screen_mtp_block.cu')
with (out/'build.log').open('w') as f:
 subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)
 line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-gpu-eager-replay'],text=True).splitlines()[-1];args=shlex.split(line)[2:-2];args[args.index('CMakeFiles/ds41-gpu-eager-replay.dir/tests/runtime/check_eager_replay.cu.o')]=str(out/'fixture.o');args[args.index('-o')+1]=str(out/'fixture');subprocess.run(args,cwd=build,stdout=f,stderr=subprocess.STDOUT,check=True)

manifest=os.environ.get('DS41_DRAFT_CAPTURE_MANIFEST','/home/llm-server/.cache/ds41-runs/decode17-normal-split5-draft1024-q3/captures/cases/manifest.json')
head=os.environ.get('DS41_DRAFT_HEAD_BF16','/home/llm-server/llm-lab/cache/hnsw-vocab/capture-v1/head5120.bf16')
env=dict(os.environ,LUCE_HIP_NO_AUTO_UMA='1',LUCE_DS41_MTP_HOST_MAPPED='1',LUCE_DS4_DRAFT_SWAP='0',LUCE_DS41_DSPARK_REFERENCE_LINEAR='1',LUCE_DS41_DSPARK_REFERENCE_QAT='0',LUCE_DS41_DSPARK_INPUT_RMS='0')
with (out/'run.log').open('w') as f, (out/'run.stderr').open('w') as e:
 command=[str(out/'fixture'),manifest,head,str(out/'output')]
 if os.environ.get('DS41_MTP_SCREEN_DRAFT'): command += ['--draft',os.environ['DS41_MTP_SCREEN_DRAFT']]
 subprocess.run(command,env=env,stdout=f,stderr=e,check=True,timeout=90)
