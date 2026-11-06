#!/usr/bin/env python3
"""ONE isolated prototype compile/link, stronger fresh posttiming oracle; NO GPU."""
from pathlib import Path
import json,hashlib,subprocess,fcntl,os,shutil,time
cache=Path.home()/'.cache/ds41-runs';old=cache/'iq2-k256-compressed-lds-source-v1';out=cache/'iq2-k256-compressed-lds-compile-v1';out.mkdir(exist_ok=False);p=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
for n,k in [('selector-gu.cu','source_sha256'),('fixture.inc','fixture_sha256'),('selector-codebooks.inc','codebooks_sha256')]:assert sha(old/n)==p[k]
h=(old/'fixture.inc').read_text();needle=' hidden_check("after_timing");';assert h.count(needle)==1;h=h.replace(needle,''' hidden_only=true;for(void*p:{bh.p,ch.p,referenceh.p,ldsh.p})CK(hipMemset(p,0xff,count*2));
 launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());
 hidden_check("after_timing");''');(out/'fixture.inc').write_text(h);(out/'selector-gu.cu').write_text((old/'selector-gu.cu').read_text().replace(str(old),str(out)));shutil.copyfile(old/'selector-codebooks.inc',out/'selector-codebooks.inc');shutil.copyfile(old/'new-helper.cuh',out/'new-helper.cuh')
for f,expected in p['original_DSO_pins'].items():assert sha(f)==expected;shutil.copyfile(f,out/Path(f).name)
cmd=[x.replace(str(old),str(out)) for x in p['compile']];link=[x.replace(str(old),str(out)) for x in p['link']];plan={'source_plan':p,'compile':cmd,'link':link,'source_sha256':sha(out/'selector-gu.cu'),'fixture_sha256':sha(out/'fixture.inc'),'codebooks_sha256':sha(out/'selector-codebooks.inc'),'new_helper_sha256':sha(out/'new-helper.cuh'),'DSO_hashes':{str(out/Path(f).name):sha(out/Path(f).name) for f in p['original_DSO_pins']},'post_timing_oracle':'all3hiddenarms+CPUexpandedBF16reference freshlyNaNpoisoned andrerunbeforefullcomparison','GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('COMPILEONLY',out,flush=True)
with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(out/'build.log').open('w') as log:
  results=[]
  for name,command in [('compile',cmd),('link',link)]:
   start=time.monotonic();r=subprocess.run(command,cwd=out,stdout=log,stderr=subprocess.STDOUT,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));results.append({'name':name,'returncode':r.returncode,'elapsed_s':time.monotonic()-start});(out/'build-result.json').write_text(json.dumps(results,indent=2)+'\n');assert r.returncode==0,name
plan['binary_sha256']=sha(out/'fixture');(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('terminal0 NO GPU; resource/ISA gate required',flush=True)
