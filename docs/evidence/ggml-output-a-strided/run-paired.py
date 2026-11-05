import pathlib,os,subprocess,json,time
out=pathlib.Path('/home/llm-server/.cache/ds41-runs/ggml-output-a');runs=[]
for mapped in [False,True]:
 for i,arm in enumerate(['baseline','candidate','candidate','baseline']):
  env=os.environ.copy();env['LD_LIBRARY_PATH']=str(out/('paired-'+arm))+':/opt/rocm/lib'
  if mapped:env['DS41_OUTPUT_A_GRAPH_MAPPED']='1'
  else:env.pop('DS41_OUTPUT_A_GRAPH_MAPPED',None)
  name=('mapped' if mapped else 'native')+f'-{i}-{arm}';t=time.time()
  with (out/(name+'.log')).open('w') as f:r=subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','--args',str(out/'check-ggml-output-a'),'--run'],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=30)
  runs.append({'name':name,'exit':r.returncode,'wall':time.time()-t});(out/'paired-run.json').write_text(json.dumps(runs,indent=2));assert r.returncode==0,name
