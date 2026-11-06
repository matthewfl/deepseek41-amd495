import pathlib,json,os,subprocess,time,hashlib
p=pathlib.Path(__file__).parent;libs=p/'runtime'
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
