import json,os,subprocess,threading,time
from pathlib import Path
root=Path('/home/llm-server/ds41-grouped-output-batched');out=Path('/home/llm-server/.cache/ds41-runs/bf16-compute-roofline')
subprocess.run(['python3','bench/run_prefill_bf16_lt.py','--build','/home/llm-server/ds41-adaptive-runtime/build/server','--output',str(out)],cwd=root,check=True)
paths=[]
for pattern in ['/sys/class/drm/card0/device/power_dpm_force_performance_level','/sys/class/drm/card0/device/pp_dpm_sclk','/sys/class/drm/card0/device/hwmon/hwmon*/power1_average','/sys/class/drm/card0/device/hwmon/hwmon*/freq1_input','/sys/class/drm/card0/device/hwmon/hwmon*/temp1_input','/sys/class/platform-profile/*/profile']:
 import glob
 paths.extend(glob.glob(pattern))
samples=[];stop=threading.Event()
def sample():
 while not stop.is_set():
  row={'time':time.time()}
  for p in paths:
   try:row[p]=Path(p).read_text().strip()
   except OSError:pass
  samples.append(row);stop.wait(.25)
thread=threading.Thread(target=sample);thread.start()
env=dict(os.environ,LD_LIBRARY_PATH=str(out)+':/opt/rocm/lib',DS41_BF16_ROOFLINE='1')
try:
 for role,n in [('square',2048),('square',4096),('square',8192),('ffn_gu',256),('ffn_down',256),('out_b',2048)]:
  with (out/f'{role}-{n}.log').open('w')as log:
   subprocess.run([str(out/'prefill-bf16-lt'),role,str(n)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
finally:
 stop.set();thread.join();(out/'power-clock.json').write_text(json.dumps(samples,indent=2)+'\n')
