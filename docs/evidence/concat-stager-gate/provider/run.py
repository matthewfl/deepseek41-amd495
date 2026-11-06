import pathlib,json,os,subprocess,time,hashlib,re
p=pathlib.Path(__file__).parent;old=pathlib.Path('/home/llm-server/.cache/ds41-runs/raw-ring-stager-qualification');libs='/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1/runtime';sdk='/home/llm-server/.cache/ds41-sdk-attach-7.14';results=[]
for ratio,hot,label in [(1,0,'ratio1'),(2,0,'ratio2'),(2,2,'mixed')]:
 for mode in ['off','on']:
  name=f'{label}-{mode}';env={k:v for k,v in json.load(open(old/'ratio1-0-env.json')).items()if k.startswith(('LUCE_','GGML_','DS41_'))};env.update({'LD_LIBRARY_PATH':libs+':'+sdk+'/lib:/opt/rocm/lib','LUCE_DS41_HC_SAME_CALL_BOUNDARY':'0','LUCE_DS41_RAW_RING_TAIL_SPANS':'1','DS41_COHORT_STATE_DUMP':str(p/(name+'.bin'))});env.pop('DS41_HC_STAGER_CONTROL',None)
  if mode=='on':env.update(LD_PRELOAD='/home/llm-server/.cache/ds41-runs/concat-vector-control/libconcat-control.so',DS41_CONCAT_VECTOR_COPY='1')
  cmd=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','--args',str(p.parent/'check-stager-provider'),str(ratio),str(hot)];(p/(name+'-env.json')).write_text(json.dumps(env,indent=2)+'\n');start=time.monotonic()
  with open(p/(name+'.log'),'w')as log:ret=subprocess.run(cmd,env=dict(os.environ,**env),stdout=log,stderr=subprocess.STDOUT,timeout=40).returncode
  result={'name':name,'returncode':ret,'seconds':time.monotonic()-start};f=p/(name+'.bin')
  if f.exists():result.update(bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
  t=(p/(name+'.log')).read_text();result['physical_lines']=[x for x in t.splitlines()if'PHYSICAL'in x or'CONCAT_PROVIDER'in x];results.append(result);(p/'results.json').write_text(json.dumps(results,indent=2)+'\n');assert ret==0,result
for label in ['ratio1','ratio2','mixed']:
 a,b=[r for r in results if r['name'].startswith(label)];assert a['sha256']==b['sha256'],(a,b);assert a['physical_lines']==b['physical_lines'],(a,b)
print('PASS actual stager state dumps and physical peaks identical OFF/ON')
