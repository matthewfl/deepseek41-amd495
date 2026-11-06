#!/usr/bin/env python3
"""One private compile-only frozen source gate. Never launches GPU."""
import pathlib,json,hashlib,shutil,subprocess,fcntl,os
cache=pathlib.Path.home()/'.cache/ds41-runs';src=cache/'iq2-selector-codebook-lds-source-v1';out=cache/'iq2-selector-codebook-lds-compile-v1';out.mkdir(exist_ok=False);p=json.loads((src/'plan.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for name,key in [('selector-gu.cu','source_sha256'),('fixture.inc','fixture_sha256'),('selector-codebooks.inc','codebooks_sha256')]:assert sha(src/name)==p[key]
for name in ['selector-gu.cu','fixture.inc','selector-codebooks.inc']:(out/name).write_text((src/name).read_text().replace(str(src),str(out)))
for f,h in p['frozen_v2_DSO_pins'].items():assert sha(pathlib.Path(f))==h;shutil.copyfile(f,out/pathlib.Path(f).name)
cmd=[x.replace(str(src),str(out)) for x in p['compile']];link=[x.replace(str(src),str(out)) for x in p['link']]
receipt={'source_plan':p,'compile':cmd,'link':link,'source_sha256':sha(out/'selector-gu.cu'),'fixture_sha256':sha(out/'fixture.inc'),'codebooks_sha256':sha(out/'selector-codebooks.inc'),'GPU_executed':False,'compile_started':True};(out/'plan.json').write_text(json.dumps(receipt,indent=2)+'\n');print(out,flush=True)
with(cache.parent/'ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with(out/'build.log').open('w') as log:
  subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));subprocess.run(link,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
receipt.update(compile_terminal=0,binary_sha256=sha(out/'fixture'));(out/'plan.json').write_text(json.dumps(receipt,indent=2)+'\n');print('COMPILE terminal0; resource/ISA review required; NO GPU',flush=True)
