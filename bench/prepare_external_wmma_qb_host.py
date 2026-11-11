#!/usr/bin/env python3
"""Build one fixed external Q_B adapter using the qualified existing dense fixture."""
import argparse,hashlib,json,pathlib,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--device',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];p=a.output.resolve();p.mkdir(exist_ok=False);device=a.device.resolve();sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();dp=json.loads((device/'plan.json').read_text())
for f,h in dp['pins'].items():assert sha(pathlib.Path(f))==h
(p/'kernel.cu').write_text((device/'kernel.cu').read_text());host=(r/'bench/external_wmma_output_b_host.cu').read_text().replace('launch_external_output_b','launch_external_qb').replace('if(role!="out_b"||n!=2048)','if(role!="q_b"||n!=2048)').replace('Only fixed outputB2048 is authorized','Only fixed Q_B2048 is selected').replace('Lt898','Lt_fixed');(p/'host.cu').write_text(host)
build=json.loads((r/'docs/evidence/external-wmma-output-b/build.json').read_text());commands={}
for role in ['kernel','host','link']:
 cmd=build[role].copy()
 for i,value in enumerate(cmd):
  if value.endswith('external_wmma_output_b_kernel.cu'):cmd[i]=str(p/'kernel.cu')
  elif value.endswith('external_wmma_output_b_host.cu'):cmd[i]=str(p/'host.cu')
  else:cmd[i]=value.replace('/home/llm-server/.cache/ds41-runs/external-wmma-outputB-v1',str(p))
 commands[role]=cmd
oldrunner=(r/'bench/run_external_wmma_output_b.py').read_text();runner=oldrunner.replace("binary=out/'external-output-b'","binary=out/'external-output-b'").replace("[('out_b',2048)]","[('q_b',2048)]").replace("sha(Path(__file__).with_name('external_wmma_output_b_host.cu'))","sha(out/'host.cu')").replace('PASS external OutputB','PASS external Q_B');(p/'run.py').write_text(runner)
plan={'commands':commands,'device_plan':str(device/'plan.json'),'device_pins':dp['pins'],'source_pins':{str(f):sha(f)for f in [r/'bench/external_wmma_output_b_host.cu',r/'bench/run_external_wmma_output_b.py',p/'kernel.cu',p/'host.cu',p/'run.py']},'scope':'single fixed externalQ_B geometry; BF16input/F32acc/F32scratch/canonicalBF16result/promotedF32 edge; compare coherent7.14 rocBLAS and preselected Lt1078; no tuning','temporary_F32_bytes':268435456,'gate':'whole adapter >=1.20x against faster current arm, full original finite/poison/FP64/immutable/guards1e-5 checks first; otherwise close without another configuration or model run','GPU_execution':False};(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');results=[]
for role,cmd in commands.items():
 t=time.monotonic()
 with(p/(role+'-build.log')).open('w')as log:res=subprocess.run(cmd,cwd=p,stdout=log,stderr=subprocess.STDOUT,timeout=60)
 results.append({'role':role,'returncode':res.returncode,'seconds':time.monotonic()-t});(p/'build-results.json').write_text(json.dumps(results,indent=2)+'\n');assert res.returncode==0,(role,res.returncode)
print(p,flush=True)
