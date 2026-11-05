#!/usr/bin/env python3
"""Explicit-run, nonblocking shared-lock diagnostic; never writes device controls."""
import argparse,json,os,pathlib,subprocess,threading,time
ROOT=pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT/'tools'))
from gpu_lock import exclusive_gpu
p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--window-ms',type=int,default=150);p.add_argument('--warmup-ms',type=int,default=0);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
if not a.run:p.error('explicit --run required (compiles and uses GPU)')
a.output.mkdir(parents=True,exist_ok=True)
with exclusive_gpu(inherit=True):
 binary=a.output/'raw-wmma-entropy'
 compile=['/opt/rocm/bin/hipcc','-O3','--offload-arch=gfx1151','-std=c++20',str(ROOT/'bench/raw_wmma_entropy.cpp'),'-o',str(binary)]
 (a.output/'commands.json').write_text(json.dumps({'compile':compile,'run':[str(binary),'--run'],'sampling_interval_seconds':0.05,'window_ms':a.window_ms,'warmup_ms':a.warmup_ms},indent=2)+'\n')
 with (a.output/'compile.log').open('w') as log:subprocess.run(compile,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
 paths=[]
 for dev in pathlib.Path('/sys/class/drm').glob('card[0-9]*/device'):
  for pattern in ('hwmon/hwmon*/power1_average','hwmon/hwmon*/power1_input','hwmon/hwmon*/freq1_input','pp_dpm_sclk'):
   for path in dev.glob(pattern):
    try:path.read_text();paths.append(path)
    except OSError:pass
 stop=threading.Event()
 def sample():
  with (a.output/'telemetry.jsonl').open('w') as log:
   while not stop.is_set():
    record={'monotonic_ns':time.monotonic_ns(),'values':{}}
    for path in paths:
     try:record['values'][str(path)]=path.read_text().strip()
     except OSError:pass
    log.write(json.dumps(record)+'\n');log.flush();stop.wait(.05)
 thread=threading.Thread(target=sample);thread.start()
 command=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(binary),'--run','--window-ms',str(a.window_ms),'--warmup-ms',str(a.warmup_ms)]
 try:
  with (a.output/'run.log').open('w') as log:
   proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
   def watchdog():
    if proc.poll() is None:proc.kill()
   timer=threading.Timer(45,watchdog);timer.start()
   try:
    for line in proc.stdout:log.write(f'{time.monotonic_ns()} {line}');log.flush()
    if proc.wait()!=0:raise RuntimeError('diagnostic failed; see run.log')
   finally:timer.cancel()
 finally:stop.set();thread.join()
 print('PASS; raw issue diagnostic only; inspect resources, NUMERIC errors and full_reference_pass, not a GEMM roofline')
