import glob,json,os,subprocess,threading,time
from pathlib import Path
r=Path('/home/llm-server/ds41-grouped-output-batched');out=Path('/home/llm-server/.cache/ds41-runs/int8-compute-reference')
cmd=['/opt/rocm/bin/hipcc','-O3','-UNDEBUG','--offload-arch=gfx1151','-std=c++17',str(r/'bench/int8_compute_reference.cpp'),'-lhipblas','-lhipblaslt','-o',str(out/'benchmark')]
(out/'compile-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
with (out/'compile.log').open('w')as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
paths=[]
for pat in ['/sys/class/drm/card0/device/power_dpm_force_performance_level','/sys/class/drm/card0/device/pp_dpm_sclk','/sys/class/drm/card0/device/hwmon/hwmon*/power1_average','/sys/class/drm/card0/device/hwmon/hwmon*/freq1_input','/sys/class/drm/card0/device/hwmon/hwmon*/temp1_input']:paths+=glob.glob(pat)
rows=[];stop=threading.Event()
def sample():
 while not stop.is_set():
  row={'time':time.time()}
  for p in paths:
   try:row[p]=Path(p).read_text().strip()
   except OSError:pass
  rows.append(row);stop.wait(.25)
thread=threading.Thread(target=sample);thread.start()
try:
 with (out/'gdb.log').open('w')as log:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'benchmark')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=90)
finally:stop.set();thread.join();(out/'power-clock.json').write_text(json.dumps(rows,indent=2)+'\n')
