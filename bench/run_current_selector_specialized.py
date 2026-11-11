#!/usr/bin/env python3
"""Fixed guarded numerical cases, then one conditional matched timing run."""
import argparse,fcntl,hashlib,json,os,pathlib,re,statistics,struct,subprocess,threading,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('artifact',type=pathlib.Path);a=ap.parse_args();p=a.artifact.resolve()
sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
plan=json.loads((p/'host-plan.json').read_text());pins={**plan['pins'],str(p/'fixture'):sha(p/'fixture')}
for f in ['/opt/rocm/lib/libamdhip64.so.7','/opt/rocm/lib/libhsa-runtime64.so.1']:pins[str(pathlib.Path(f).resolve())]=sha(f)
def checkpins():
 for f,h in pins.items():assert sha(f)==h,f
checkpins();result={'scope':'current-selector K64 versus fixed selector producer K32, raw paired G/U only','pins':pins,'records':[]}
env={k:v for k,v in os.environ.items() if not k.startswith(('ROCP','ATT_','HSA_TOOLS','GGML_','LUCE_','DS41_')) and k not in ['LD_PRELOAD','LD_AUDIT']};env.update(LD_LIBRARY_PATH=str(p)+':/opt/rocm/lib',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for phase in ['numerical','timing']:
  out=p/phase;out.mkdir(exist_ok=False);runenv=dict(env)
  if phase=='numerical':runenv['DS41_NUMERICAL_ONLY']='1'
  cmd=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','start','-ex','info sharedlibrary','-ex','info proc mappings','-ex','continue','-ex','thread apply all bt','--args',str(p/'fixture')]
  start=time.monotonic();stop=threading.Event();errors=[]
  def sample():
   try:
    with(out/'gpu-metrics.jsonl').open('w')as f:
     while not stop.is_set():
      t=time.monotonic_ns();raw=pathlib.Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();z=time.monotonic_ns();assert len(raw)==264 and struct.unpack_from('<HBB',raw)==(264,3,0);f.write(json.dumps({'mono_begin_ns':t,'mono_end_ns':z,'raw_hex':raw.hex()})+'\n');f.flush();stop.wait(.05)
   except Exception as exc:errors.append(repr(exc))
  thread=threading.Thread(target=sample);thread.start()
  try:
   with(out/'gdb.log').open('w')as f,(out/'stdout-marks.jsonl').open('w')as marks:
    child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=runenv,text=True)
    for line in child.stdout:marks.write(json.dumps({'mono_ns':time.monotonic_ns(),'line':line.rstrip()})+'\n');marks.flush();f.write(line);f.flush()
    code=child.wait()
  finally:stop.set();thread.join()
  text=(out/'gdb.log').read_text();rec={'phase':phase,'command':cmd,'returncode':code,'wall_seconds':time.monotonic()-start,'sensor_errors':errors};result['records'].append(rec)
  (p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(phase,'terminal',code,flush=True);checkpins()
  assert code==0 and 'exited normally' in text and 'PASS all rawGU full/tails checks' in text
  assert not errors
  assert text.count('bit_mismatches0')==6 and text.count('spots64 FP64_NMSE')==3 and text.count('guards=1 input_snapshots=1')==3
  for n in ['libggml-base.so.0','libamdhip64.so','libhsa-runtime64.so']:
   paths={pathlib.Path(l.split()[-1]).resolve()for l in text.splitlines()if n in l and l.split()and l.split()[-1].startswith('/')};assert paths,(n,'no actual mapping');assert all(str(f)in pins and sha(f)==pins[str(f)]for f in paths),(n,paths)
  rec.update(pins_before_after_equal=True,actual_runtime_maps_pass=True,numerical_and_owner_checks_pass=True)
  if phase=='numerical':assert 'WINDOW' not in text
  else:
   assert 'PASS post_timing_outputs_and_owners=1' in text
   matches=re.findall(r'WINDOW(\d) arm(\d) reps(\d+) per_launch_ms([0-9.e+-]+) total_ms([0-9.e+-]+)',text);assert len(matches)==8
   windows=[dict(window=int(w),arm=int(a),launches=int(n),mean_ms=float(m),elapsed_ms=float(e))for w,a,n,m,e in matches];assert all(w['elapsed_ms']>=1000 for w in windows)
   means=[statistics.mean(w['mean_ms']for w in windows if w['arm']==a)for a in [0,1]];rounds=[]
   for r in [0,1]:
    part=windows[r*4:r*4+4];assert [w['arm']for w in part]==[0,1,1,0];rounds.append(statistics.mean(w['mean_ms']for w in part if w['arm']==0)/statistics.mean(w['mean_ms']for w in part if w['arm']==1))
   rec.update(windows=windows,baseline_mean_ms=means[0],candidate_mean_ms=means[1],speedup=means[0]/means[1],round_speedups=rounds,gate_PASS=means[0]/means[1]>=1.25 and all(r>1 for r in rounds));print('RESULT',rec['speedup'],rounds,flush=True)
  (p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
