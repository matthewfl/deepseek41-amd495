import pathlib,json,subprocess,os,fcntl
r=pathlib.Path.home()/'.cache/ds41-runs/routed-ffn-current-bc393';p=json.loads((r/'plan.json').read_text())
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as l:
 fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with (r/'driver.log').open('w') as log:
  done=subprocess.run(['timeout','120',*p['argv']],env=os.environ|p['environment'],stdout=log,stderr=subprocess.STDOUT);(r/'completion.json').write_text(json.dumps({'returncode':done.returncode})+'\n');done.check_returncode()
