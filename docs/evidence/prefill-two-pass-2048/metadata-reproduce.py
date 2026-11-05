import pathlib,json,os,subprocess
r=pathlib.Path('/home/llm-server/ds41-two-pass-2048');o=pathlib.Path('/home/llm-server/.cache/ds41-runs/prefill-two-pass-2048')
receipt=json.loads((r/'docs/evidence/prefill-two-pass-integration/metadata-receipt.json').read_text());cmd=receipt['command'];cmd[-1]='2048'
for label in ['baseline','candidate']:
 lib=o/label/'lib';env=dict(os.environ);env.update(receipt['profile_environment']);env['LD_LIBRARY_PATH']=f'{lib}:{lib}/ggml-hip:/opt/rocm/lib'
 (o/f'metadata-{label}-command.json').write_text(json.dumps({'command':cmd,'profile_environment':receipt['profile_environment'],'library_path':env['LD_LIBRARY_PATH']},indent=2)+'\n')
 with (o/f'metadata-{label}.log').open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
 print(label,'metadata terminal',flush=True)
