"""Read-only host/process/sysfs telemetry; never changes device controls."""
import json,time
from pathlib import Path
out=Path(__file__).resolve().parent
binary=(out/'runtime/ds41-server').resolve()
files=[Path('/proc/meminfo'),Path('/proc/pressure/memory')]
for dev in Path('/sys/class/drm').glob('card*/device'):
 for name in ['gpu_busy_percent','mem_busy_percent','pp_dpm_sclk','pp_dpm_mclk']:
  if (dev/name).exists():files.append(dev/name)
 for hw in dev.glob('hwmon/hwmon*'):
  for name in ['power1_average','power1_input','temp1_input','freq1_input']:
   if (hw/name).exists():files.append(hw/name)
with (out/'process-gpu-samples.jsonl').open('x') as log:
 while not (out/'launcher-result.json').exists():
  item={'monotonic_ns':time.monotonic_ns(),'realtime_ns':time.time_ns(),'files':{},'processes':{}}
  for p in files:
   try:item['files'][str(p)]=p.read_text()
   except OSError:pass
  for p in Path('/proc').iterdir():
   if not p.name.isdigit():continue
   try:
    if (p/'exe').resolve()!=binary:continue
    item['processes'][p.name]={n:(p/n).read_text() for n in ['status','stat','io']}
   except OSError:pass
  log.write(json.dumps(item)+'\n');log.flush()
  time.sleep(15)
