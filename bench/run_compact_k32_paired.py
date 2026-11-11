#!/usr/bin/env python3
"""One fixed numerical gate, then conditional two-case ABBA; no retries."""
import pathlib,json,hashlib,fcntl,subprocess,os,re,statistics,time,threading,struct
p=pathlib.Path.home()/'.cache/ds41-runs/compact-k32-paired-host-v2';plan=json.loads((p/'plan.json').read_text());build=json.loads((p/'build-result.json').read_text());assert build['exit']==0;pins={str(p/'fixture'):build['binary_sha256'],**plan['pins']};sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
for f in ['/opt/rocm/lib/libamdhip64.so.7','/opt/rocm/lib/libhsa-runtime64.so.1']:pins[str(pathlib.Path(f).resolve())]=sha(f)
def checkpins():
 for f,h in pins.items():assert sha(f)==h,f
checkpins();records=[];env={k:v for k,v in os.environ.items()if not k.startswith(('ROCP','ATT_','HSA_TOOLS','GGML_','LUCE_','DS41_'))and k not in ['LD_PRELOAD','LD_AUDIT']};env['LD_LIBRARY_PATH']=str(p)+':/opt/rocm/lib';env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');result={'scope':'fixed current cached-selector versus one-bank K32 paired complete GU','predeclared_gate':'at least1.25x each q128/q341, with both ABBA round directions positive','pins':pins,'records':records}
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for phase in ['numerical','timing']:
  for q in [128,341]:
   out=p/(phase+'-q'+str(q));out.mkdir(exist_ok=False);runenv=dict(env)
   if phase=='numerical':runenv['DS41_K32_NUMERICAL_ONLY']='1'
   cmd=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','start','-ex','info sharedlibrary','-ex','info proc mappings','-ex','continue','-ex','thread apply all bt','--args',str(p/'fixture'),str(q)];start=time.monotonic()
   stop=threading.Event();sensor_errors=[]
   def sample():
    try:
     with(out/'gpu-metrics.jsonl').open('w')as f:
      while not stop.is_set():
       a=time.monotonic_ns();raw=pathlib.Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();z=time.monotonic_ns();assert len(raw)==264 and struct.unpack_from('<HBB',raw)==(264,3,0);f.write(json.dumps({'mono_begin_ns':a,'mono_end_ns':z,'raw_hex':raw.hex()})+'\n');f.flush();stop.wait(.05)
    except Exception as exc:sensor_errors.append(repr(exc))
   sensor=threading.Thread(target=sample);sensor.start()
   try:
    with(out/'gdb.log').open('w')as f,(out/'stdout-marks.jsonl').open('w')as marks:
     child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=runenv,text=True)
     for line in child.stdout:marks.write(json.dumps({'mono_ns':time.monotonic_ns(),'line':line.rstrip('\n')})+'\n');marks.flush();f.write(line);f.flush()
     returncode=child.wait()
   finally:stop.set();sensor.join()
   text=(out/'gdb.log').read_text();rec={'phase':phase,'queries':q,'command':cmd,'returncode':returncode,'wall_seconds':time.monotonic()-start};records.append(rec);(p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(phase,q,'terminal',returncode,flush=True);checkpins()
   if returncode:raise SystemExit(returncode)
   assert 'exited normally' in text and 'PASS canonical/cached/pairedK32 IQ2 GU' in text
   assert 'CHECK FP64spots32' in text and 'CPUdecoded_words188743680' in text;assert not sensor_errors
   for n in ['libggml-hip.so.0','libggml-base.so.0','libamdhip64.so','libhsa-runtime64.so']:
    paths={pathlib.Path(l.split()[-1]).resolve()for l in text.splitlines()if n in l and l.split()and l.split()[-1].startswith('/')};assert paths,(n,'no actual mapping');assert all(str(f)in pins and sha(f)==pins[str(f)]for f in paths),(n,paths)
   rec.update(actual_runtime_maps_pass=True,telemetry_errors=sensor_errors)
   assert text.count('IMMUTABLE_ROUTED pointer_arrays_formats exact1')==2
   if phase=='numerical':assert 'BEGIN phasewarmup' not in text and 'WINDOW 'not in text
   else:
    ws=[{'arm':int(m[0]),'window':int(m[1]),'mean_ms':float(m[2])}for m in re.findall(r'WINDOW phasetiming arm(\d) window(\d+) queries\d+ launches\d+ elapsed_ms[0-9.]+ mean_ms([0-9.]+)',text)];assert len(ws)==8
    med=[statistics.mean([w['mean_ms']for w in ws if w['arm']==a])for a in [0,1]];pairs=[]
    for round in [0,1]:
     part=ws[round*4:round*4+4];pairs.append(statistics.mean([w['mean_ms']for w in part if w['arm']==0])/statistics.mean([w['mean_ms']for w in part if w['arm']==1]))
    rec.update(windows=ws,baseline_mean_ms=med[0],candidate_mean_ms=med[1],speedup=med[0]/med[1],round_speedups=pairs,gate_PASS=med[0]/med[1]>=1.25 and all(z>1 for z in pairs));print('RESULT',q,rec['speedup'],rec['round_speedups'],flush=True)
   (p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
result['both_case_followup_gate_PASS']=all(r['gate_PASS']for r in records if r['phase']=='timing');(p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print('ALL terminal, followup gate',result['both_case_followup_gate_PASS'],flush=True)
