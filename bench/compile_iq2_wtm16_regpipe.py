#!/usr/bin/env python3
"""ONE isolated compile/link of pinned WTM16 pipeline source; NO GPU."""
from pathlib import Path
import json,shutil,hashlib,subprocess,os,fcntl,time
old=Path.home()/'.cache/ds41-runs/iq2-wtm16-regpipe-source-v1';out=Path.home()/'.cache/ds41-runs/iq2-wtm16-regpipe-compile-v1';out.mkdir(exist_ok=False);p=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
for f,h in p['emitted_sha256'].items():assert sha(old/f)==h;shutil.copy2(old/f,out/f)
cmd=[x.replace(str(old),str(out)) for x in p['compile']];link=[x.replace(str(old),str(out)) for x in p['link']];p.update(compile=cmd,link=link,build_executed=True);(out/'plan.json').write_text(json.dumps(p,indent=2)+'\n');print(out,flush=True)
with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for f,h in {**p['sourcepins'],**p['linkpins']}.items():assert sha(f)==h
 with(out/'build.log').open('w') as log:
  results=[]
  for phase,c in [('compile',cmd),('link',link)]:
   t=time.monotonic();r=subprocess.run(c,cwd=p['cwd'],stdout=log,stderr=subprocess.STDOUT,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));results.append({'phase':phase,'returncode':r.returncode,'elapsed_s':time.monotonic()-t});(out/'build-result.json').write_text(json.dumps(results,indent=2)+'\n');assert r.returncode==0
 for f,h in {**p['sourcepins'],**p['linkpins']}.items():assert sha(f)==h
print('terminal0 NO GPU; resource/schedule gate required',flush=True)
