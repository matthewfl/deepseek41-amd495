import pathlib,subprocess,os,json
r=pathlib.Path('/home/llm-server/ds41-two-pass-2048');o=pathlib.Path('/home/llm-server/.cache/ds41-runs/prefill-two-pass-2048');g=r/'runtime/deps/llama.cpp/ggml';lib=o/'candidate/lib';env=dict(os.environ);env.update(json.loads(pathlib.Path('/home/llm-server/ds41-adaptive-runtime/docs/evidence/four-stream-pad8-screen-16k/launch-receipt.json').read_text())['environment']);env['LD_LIBRARY_PATH']=f'{lib}:{lib}/ggml-hip:/opt/rocm/lib'
cmd=['/opt/rocm/bin/hipcc','-O2','-UNDEBUG','-DGGML_USE_HIP','-DDS41_TWO_PASS_TOKENS=2048','--offload-arch=gfx1151','-std=c++20',*[f'-I{x}' for x in [g/'include',g/'src',r/'runtime/src']],str(r/'bench/time_prefill_two_pass_operator.cpp'),f'-L{lib}',f'-L{lib}/ggml-hip',f'-Wl,-rpath,{lib}',f'-Wl,-rpath,{lib}/ggml-hip','-lggml','-lggml-base','-lggml-hip','-o',str(o/'time-operator')]
(o/'timing-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
with (o/'timing-build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=45)

for iteration,mode in enumerate(('baseline','candidate','candidate','baseline')):
 lib=o/mode/'lib';env.update(json.loads(pathlib.Path('/home/llm-server/ds41-adaptive-runtime/docs/evidence/four-stream-pad8-screen-16k/launch-receipt.json').read_text())['environment']);env['LD_LIBRARY_PATH']=f'{lib}:{lib}/ggml-hip:/opt/rocm/lib'
 cmd=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(o/'time-operator'),'--run',str(o/f'{mode}-output.bin')]
 with (o/f'{iteration}-{mode}-timing.log').open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=35)
