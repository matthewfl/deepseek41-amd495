#!/usr/bin/env python3
import pathlib,json,subprocess,os,time,hashlib,statistics
root=pathlib.Path(__file__).resolve().parents[1];main=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');out=pathlib.Path('/home/llm-server/.cache/ds41-runs/raw-ring-stager-qualification');profile=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-fused64-marker-profile-v1');env=dict(os.environ);env.update(json.loads((profile/'launch-receipt.json').read_text())['environment']);lib=main/'build/server/runtime/deps/llama.cpp/ggml/src';env['LD_LIBRARY_PATH']=f'{lib}:{lib}/ggml-hip:/opt/rocm/lib';env['LUCE_DS41_HC_SAME_CALL_BOUNDARY']='0';env['GGML_CUDA_DS41_PREFILL_FUSED64']='1'
model=json.loads((main/'docs/evidence/prefill-dot-budget/descriptors.json').read_text())['model_path'];records=[]
for arm in [0,1]:
 e=dict(env,LUCE_DS41_RAW_RING_TAIL_SPANS=str(arm));name='owner-'+str(arm);cmd=[str(out/'ds41-prefill-owner-sizing'),model,str(main/'state/checkpoint.sqlite'),'--four-cohort-envelope','2048'];(out/(name+'-env.json')).write_text(json.dumps(e,indent=2)+'\n')
 with(out/(name+'.log')).open('w')as f:r=subprocess.run(cmd,env=e,stdout=f,stderr=subprocess.STDOUT,timeout=120)
 assert r.returncode==0,(name,r.returncode);records.append({'case':name,'returncode':r.returncode})
for name,ratio,hot,extra in [('ratio1',1,0,{}),('ratio2',2,0,{}),('mixed',2,3,{})]:
 hashes=[]
 for arm in [0,1]:
  stem=name+'-'+str(arm);dump=out/(stem+'.bin');e=dict(env,DS41_COHORT_FIXTURE='1',DS41_COHORT_ROWS='2048',DS41_COHORT_MEMBERS='4',DS41_COHORT_TAIL='6',DS41_COHORT_CANONICAL_ARENA='1',LUCE_DS41_RAW_RING_TAIL_SPANS=str(arm),DS41_COHORT_STATE_DUMP=str(dump));e.update(extra)
  for k in ['DS41_COHORT_SHARED_MXFP8','DS41_COHORT_OWNER_COMPARE','DS41_HC_STAGER_CONTROL','LUCE_DS41_CAUSAL_DECODER_TAIL','LUCE_DS41_KV_ONLY_SOURCE_PREFIX']:e.pop(k,None)
  (out/(stem+'-env.json')).write_text(json.dumps(e,indent=2)+'\n');cmd=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','set print thread-events off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'ds41-gpu-stager_executor'),str(ratio),str(hot)];start=time.monotonic()
  with(out/(stem+'.log')).open('w')as f:r=subprocess.run(cmd,env=e,stdout=f,stderr=subprocess.STDOUT,timeout=150)
  text=(out/(stem+'.log')).read_text();assert r.returncode==0 and 'exited normally' in text and 'PASS actual coordinator 4' in text,(stem,r.returncode);digest=hashlib.sha256(dump.read_bytes()).hexdigest();hashes.append(digest);records.append({'case':stem,'returncode':r.returncode,'seconds':time.monotonic()-start,'bytes':dump.stat().st_size,'sha256':digest});print(records[-1],flush=True)
 assert hashes[0]==hashes[1],name
 (out/'results.json').write_text(json.dumps(records,indent=2)+'\n')
print('PASS owner family and stager OFF/ON state equivalence')
