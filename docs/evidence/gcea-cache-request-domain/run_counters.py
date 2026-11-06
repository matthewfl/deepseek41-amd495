import pathlib,json,subprocess,fcntl,os
r=pathlib.Path.home()/'.cache/ds41-runs/cache-request-domain-source';p=json.loads((r/'plan.json').read_text());done=[]
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as l:
 fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for c in p['cases']:
  if c['case'].startswith('dispatch-'):continue
  out=r/c['case'];out.mkdir(exist_ok=True)
  with (out/'driver.log').open('w') as log:
   d=subprocess.run(['timeout','90',*c['argv']],env=os.environ|c['environment'],stdout=log,stderr=subprocess.STDOUT);done.append({'case':c['case'],'returncode':d.returncode});(r/'completion.json').write_text(json.dumps(done,indent=2)+'\n');d.check_returncode()
