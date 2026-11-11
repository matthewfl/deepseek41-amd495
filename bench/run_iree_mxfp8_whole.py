#!/usr/bin/env python3
"""Numerical-first whole-MXFP8-operator comparison. No model, IREE VM or SDK."""
import pathlib,json,hashlib,subprocess,os,time,signal,fcntl,re,threading,struct
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--artifact',type=pathlib.Path,required=True);ap.add_argument('--numerical-only',action='store_true');args=ap.parse_args()
p=args.artifact.resolve();sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
out=p/('numerical-v1' if args.numerical_only else 'timing-v1');out.mkdir(exist_ok=False)
plan=json.loads((p/'build-plan.json').read_text());module=pathlib.Path(plan['module']);assert sha(module)==plan['module_sha256']
files=[p/'host',p/'host.cpp',module,p/'build-plan.json',p/'build-result.json',pathlib.Path(__file__)];pins={str(f):sha(f)for f in files}
assert sha(files[1])==plan['source_sha256']
ggml=pathlib.Path.home()/'.cache/ds41-runs/profile-128k-sizing-v1/lib'
libs={n:pathlib.Path(f).resolve()for n,f in [('HIP','/opt/rocm/lib/libamdhip64.so.7'),('HSA','/opt/rocm/lib/libhsa-runtime64.so.1'),('hipBLAS','/opt/rocm/lib/libhipblas.so.3'),('rocBLAS','/opt/rocm/lib/librocblas.so.5'),('ggml',ggml/'libggml.so.0'),('ggml_base',ggml/'libggml-base.so.0'),('ggml_HIP',ggml/'libggml-hip.so.0')]};pins.update({str(f):sha(f)for f in libs.values()})
def pincheck():
 for f,h in pins.items():assert sha(f)==h,(f,'changed')
def descendants(pid):
 seen={pid};again=True
 while again:
  again=False
  for d in pathlib.Path('/proc').iterdir():
   if not d.name.isdigit():continue
   try:parent=int((d/'stat').read_text().rsplit(')',1)[1].split()[1])
   except (OSError,ValueError,IndexError):continue
   if parent in seen and int(d.name)not in seen:seen.add(int(d.name));again=True
 return seen
stop=threading.Event();errors=[]
def sample():
 try:
  with(out/'gpu-metrics.jsonl').open('w')as f:
   while not stop.is_set():
    a=time.monotonic_ns();b=pathlib.Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();z=time.monotonic_ns();assert len(b)==264 and struct.unpack_from('<HBB',b)==(264,3,0);f.write(json.dumps({'mono_begin_ns':a,'mono_end_ns':z,'raw_hex':b.hex()})+'\n');f.flush();stop.wait(max(0,.05-(time.monotonic_ns()-a)/1e9))
 except Exception as e:errors.append(repr(e))
cmd=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt','-ex','info sharedlibrary','--args',str(p/'host'),str(module)]
env={k:v for k,v in os.environ.items()if not k.startswith(('ROCP','ATT_','HSA_TOOLS','GGML_','LUCE_','DS41_','KOKKOS_TOOLS'))and k not in ['LD_PRELOAD','LD_AUDIT']};env.update(LD_LIBRARY_PATH=str(ggml)+':/opt/rocm/lib',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
if args.numerical_only:env['DS41_NUMERICAL_ONLY']='1'
(out/'plan.json').write_text(json.dumps({'command':cmd,'pins':pins,'environment':{k:env[k]for k in ['LD_LIBRARY_PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},'deadline_s':180,'kill_grace_s':5,'material_gate':'actual GGML complete operator / fused complete operator >=1.20 before integration; no raw-GEMM-only gain claim','IREE_runtime_VM_used':False,'SDK_used':False},indent=2)+'\n')
try:
 with(pathlib.Path('/home/llm-server/llm-lab/run/suite.lock')).open('a')as suite,(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as gpu:
  fcntl.flock(suite,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);pincheck();t0=time.monotonic();known=set();native_maps_pass=False;reason='normal';thread=threading.Thread(target=sample);thread.start()
  try:
   with(out/'gdb.log').open('w')as log:
    child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print('START',child.pid,out,flush=True)
    try:
     while child.poll()is None:
      known|=descendants(child.pid);text=(out/'gdb.log').read_text(errors='replace');match=re.search(r'BEGIN pid(\d+)',text)
      if not native_maps_pass and match and 'CANDIDATE phasebefore_timing'in text:
       maps=(pathlib.Path('/proc')/match.group(1)/'maps').read_text();(out/'actual-loaded-maps.txt').write_text(maps)
       for name,f in libs.items():
        paths={pathlib.Path(l.split()[-1]).resolve()for l in maps.splitlines()if f.name.split('.so')[0]+'.so'in l};assert f in paths,(name,paths,f)
        assert all(sha(path)==pins[str(f)]for path in paths),(name,'mappedidentity')
       native_maps_pass=True
      if time.monotonic()-t0>180:reason='deadline';break
      time.sleep(.05)
    finally:
     if child.poll()is None:
      known|=descendants(child.pid)
      for pid in sorted(known,reverse=True):
       try:os.kill(pid,signal.SIGTERM)
       except ProcessLookupError:pass
      try:child.wait(timeout=5)
      except subprocess.TimeoutExpired:pass
      for pid in sorted(known,reverse=True):
       try:os.kill(pid,signal.SIGKILL)
       except ProcessLookupError:pass
     rc=child.wait()
  finally:stop.set();thread.join()
  pincheck();r={'exit':rc,'reason':reason,'wall_s':time.monotonic()-t0,'pins_before_after_equal':True,'native_maps_pass':native_maps_pass,'telemetry_errors':errors,'known_process_tree':sorted(known)};(out/'run-result.json').write_text(json.dumps(r,indent=2)+'\n');print('TERMINAL',r,flush=True);assert rc==0 and reason=='normal'and native_maps_pass and not errors
  text=(out/'gdb.log').read_text();assert 'exited normally'in text and 'PASS MXFP8_WHOLE_OP'in text;assert text.count('CANDIDATE phasebefore_timing')==text.count('CANDIDATE phaseafter_timing')==1;assert text.count('MEASURE order')==(0 if args.numerical_only else 8)
except BaseException as exc:
 if not(out/'run-result.json').exists():
  (out/'run-result.json').write_text(json.dumps({'exit':locals().get('rc',1),'failure':repr(exc),'known_process_tree':sorted(locals().get('known',set())),'native_maps_pass':locals().get('native_maps_pass',False),'telemetry_errors':errors},indent=2)+'\n')
 raise
