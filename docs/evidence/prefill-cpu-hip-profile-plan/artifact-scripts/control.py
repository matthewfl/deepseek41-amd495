import json,time,urllib.request,subprocess,os,signal
from profile_clock import calibrate
from pathlib import Path
out=Path(__file__).resolve().parent
native=None
for attempt in range(900):
 if (out/'launcher-result.json').exists():raise SystemExit('launcher exited before readiness')
 try:
  with urllib.request.urlopen('http://127.0.0.1:8142/health',timeout=2) as r:
   if r.status==200:break
 except OSError:pass
 time.sleep(1)
else:raise SystemExit('readiness deadline expired; inspect live launcher before any restart')
for entry in Path('/proc').iterdir():
 if not entry.name.isdigit():continue
 try:
  if (entry/'exe').resolve()==(out/'runtime/ds41-server').resolve():
   native=int(entry.name);(out/'native-maps.txt').write_text((entry/'maps').read_text());break
 except OSError:pass
if native is None:raise SystemExit('cannot authenticate native process')
(out/'control-clock.json').write_text(json.dumps({'native_pid':native,'realtime_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns()})+'\n')
calibrate(out/'query-clock-before.json')
for name in ['initial']:
 with urllib.request.urlopen('http://127.0.0.1:8142/metrics',timeout=5) as r:(out/(name+'-metrics.json')).write_bytes(r.read())
cpu_gate_events=[]
def cpu_gate(action):
 # Reauthenticate every signal, not just once at readiness. The frozen native
 # has no application SIGUSR2 handler; gprofng owns the paused/resume gate.
 if (Path('/proc')/str(native)/'exe').resolve()!=(out/'runtime/ds41-server').resolve():
  raise RuntimeError('native identity changed before CPU sampling signal')
 if not (out/'cpu.er').exists():raise RuntimeError('gprofng experiment not initialized')
 before={'monotonic_ns':time.monotonic_ns(),'realtime_ns':time.time_ns()}
 os.kill(native,signal.SIGUSR2)
 cpu_gate_events.append({'action':action,'pid':native,'signal':'SIGUSR2','before':before,
  'after':{'monotonic_ns':time.monotonic_ns(),'realtime_ns':time.time_ns()}})
 (out/'cpu-gate-events.json').write_text(json.dumps(cpu_gate_events,indent=2)+'\n')
cpu_gate('resume_after_ready')
with (out/'control-driver.log').open('w') as log:
 process=subprocess.Popen(['python3',str(out/'diagnostic_driver.py'),'--url','http://127.0.0.1:8142','--streams','4','--context-tokens','16384','--prefill-only','--workload','diverse','--deadline','900','--output',str(out/'control16k')],cwd='/home/llm-server/ds41-adaptive-runtime',stdout=log,stderr=subprocess.STDOUT)
 while process.poll() is None:
  text=(out/'server.log').read_text(errors='replace')
  if 'fallback=preflight_ordinary512' in text or 'fallback=ordinary512' in text or '[ds41-prefill-cohort] formed=0' in text or any('selected_rows=' in line and 'selected_rows=2048 ' not in line for line in text.splitlines() if '[ds41-prefill-preflight]' in line):
   process.terminate(); process.wait(); os.kill(native,signal.SIGTERM)
   (out/'invalid-path.json').write_text(json.dumps({'reason':'cohort fallback; no 2048 throughput claim'})+'\n')
   raise SystemExit('unexpected cohort fallback')
  time.sleep(2)
 result=process
cpu_gate('pause_after_requests')
calibrate(out/'query-clock-after.json')
text=(out/'server.log').read_text(errors='replace')
if 'selected_rows=2048 ' not in text or '[ds41-prefill-cohort] formed=1 members=4' not in text:
 os.kill(native,signal.SIGTERM)
 raise SystemExit('missing actual2048 four-member formation proof')
try:
 with urllib.request.urlopen('http://127.0.0.1:8142/metrics',timeout=5) as r:(out/'final-metrics.json').write_bytes(r.read())
finally:
 (out/'control-result.json').write_text(json.dumps({'returncode':result.returncode,'native_pid':native,'stop_reason':'four fresh16K attribution profile complete; stop authenticated native cleanly'})+'\n')
 os.kill(native,signal.SIGTERM)
raise SystemExit(result.returncode)
