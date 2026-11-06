#!/usr/bin/env python3
"""One authorized counter pass on an unchanged, already-qualified raw binary."""
import ast,json,os,pathlib,signal,subprocess,threading,time
p=pathlib.Path.home()/'.cache/ds41-runs/raw-wmma-cycle-calibration';records=[];s=pathlib.Path(__file__).with_name('run_native_raw_prefetch.py').read_text().replace('run-completion.json','completion.json');node=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef)and x.name=='run');exec(compile(ast.Module(body=[node],type_ignores=[]),'<shared-bounded-run>','exec'));signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()));plan=json.loads((p/'plan.json').read_text());stop=threading.Event();paths=[]
for d in pathlib.Path('/sys/class/drm').glob('card[0-9]*/device'):
 for pattern in ['hwmon/hwmon*/freq1_input','hwmon/hwmon*/power1_average','pp_dpm_sclk']:
  paths.extend(d.glob(pattern))
def sample():
 with(p/'telemetry.jsonl').open('w')as f:
  while not stop.is_set():
   row={'monotonic_ns':time.monotonic_ns(),'read_only':{}}
   for path in paths:
    try:row['read_only'][str(path)]=path.read_text().strip()
    except OSError:pass
   f.write(json.dumps(row)+'\n');f.flush();stop.wait(.1)
t=threading.Thread(target=sample);t.start()
try:run('counter',plan['argv'],env=os.environ|plan['environment'],limit=60)
finally:stop.set();t.join()
print('Counter process normal0; inspect onepass, phase, oracles and dimensions before conclusions')
