import pathlib,json,subprocess,os,hashlib,time
p=pathlib.Path(__file__).parent;base=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1/runtime');exe='/home/llm-server/.cache/ds41-runs/prefill-raster-m4/pipeline-8192';out=[]
for idx,arm in enumerate(['baseline','candidate','candidate','baseline']):
 env={**os.environ,'LD_LIBRARY_PATH':str(base if arm=='baseline'else p/'runtime')+':/opt/rocm/lib','DS41_FFN_NATIVE_DIR':'/home/llm-server/.cache/ds41-runs/prefill-native-big-payloads','DS41_FFN_EVENT_REPEATS':'5','DS41_FFN_OUTPUT_DUMP':str(p/f'output-{idx}.bin')};log=p/f'abba-{idx}-{arm}.log';t=time.monotonic()
 with open(log,'w')as f:r=subprocess.run(['gdb','--batch','-ex','set pagination off','-ex','run','-ex','thread apply all bt','--args',exe,'--run'],env=env,stdout=f,stderr=subprocess.STDOUT)
 s=log.read_text();assert r.returncode==0 and 'exited normally' in s and s.count('bitexact=1')==3,(arm,r.returncode,s[-1500:]);dump=p/f'output-{idx}.bin';h=hashlib.sha256(dump.read_bytes()).hexdigest();out.append({'arm':arm,'seconds':time.monotonic()-t,'output_sha256':h,'results':[x for x in s.splitlines()if x.startswith('RESULT')]});(p/'abba-results.json').write_text(json.dumps(out,indent=2)+'\n');print(arm,h,flush=True)
assert len({x['output_sha256']for x in out})==1
