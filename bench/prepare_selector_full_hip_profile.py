#!/usr/bin/env python3
"""Prepare immutable baseline + SDK HIP/kernel/marker plan; never launch."""
import argparse,difflib,hashlib,json,pathlib,shutil
ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();out=a.output.resolve();out.mkdir(exist_ok=False)
base=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();receipt=json.load(open(base/'snapshot-receipt.json'));launch=json.load(open(base/'launch-receipt.json'))
assert receipt['pins']['libggml-hip.so.0']=='d42af260b1ecea6d3c99787dcbe033967b2a4bd728daffbe7fb65cfe4bd0bef3'
assert shutil.disk_usage(out).free>=32*2**30
(out/'runtime').mkdir();(out/'expected-prompts').mkdir()
for name,h in receipt['pins'].items():
 src=base/'runtime'/name;assert sha(src)==h;shutil.copy2(src,out/'runtime'/name);assert sha(out/'runtime'/name)==h
for f in ['server.toml','profile_clock.py','diagnostic_driver.py','sample.py']:shutil.copy2(base/f,out/f)
for i in range(4):shutil.copy2(base/f'control128k/prompt-{i}.json',out/f'expected-prompts/prompt-{i}.json')
for f in ['snapshot-receipt.json','launch-receipt.json']:shutil.copy2(base/f,out/('baseline-'+f))
# Preserve baseline native argv verbatim, changing only immutable snapshot pathname.
argv=launch['command'][launch['command'].index('--args')+1:];assert argv[0]==str(base/'runtime/ds41-server');argv[0]=str(out/'runtime/ds41-server')
(out/'native-command.json').write_text(json.dumps(argv,indent=2)+'\n');(out/'baseline-environment.json').write_text(json.dumps(launch['environment'],indent=2)+'\n')
# Same authenticated native controller/protocol; add stronger guards rather than new workload machinery.
s=(base/'control.py').read_text().replace("'--deadline','3600'","'--deadline','1800'")
needle="calibrate(out/'query-clock-after.json')"
checks="""summary=json.loads((out/'control128k/summary.json').read_text());rows=summary.get('results',[])
assert summary.get('accepted') is True and len(rows)==4
assert sum(r.get('prefilled_tokens',0) for r in rows)==524288
assert all(r.get('actual_prompt_tokens')==131072 and r.get('prefilled_tokens')==131072 and r.get('cached_prefix_tokens')==0 and r.get('uncached_prompt') is True for r in rows)
for i in range(4):assert json.loads((out/f'control128k/prompt-{i}.json').read_text())==json.loads((out/f'expected-prompts/prompt-{i}.json').read_text()), 'prompt differs'
maps=(out/'native-maps.txt').read_text()
for lib in ['libamdhip64.so','libhsa-runtime64.so']:
 paths={line.split()[-1]for line in maps.splitlines()if lib in line}
 assert paths and all(path.startswith('/opt/rocm')for path in paths),(lib,paths)
 expected=Path('/opt/rocm/lib')/('libamdhip64.so.7'if lib.startswith('libamdhip64')else'libhsa-runtime64.so.1')
 assert all(__import__('hashlib').sha256(Path(path).read_bytes()).digest()==__import__('hashlib').sha256(expected.read_bytes()).digest()for path in paths),(lib,'native byte identity')
(out/'native-runtime-map-pins.json').write_text(json.dumps({path:__import__('hashlib').sha256(Path(path).read_bytes()).hexdigest()for line in maps.splitlines()if any(lib in line for lib in ['libamdhip64.so','libhsa-runtime64.so'])for path in [line.split()[-1]]},indent=2)+'\\n')
"""
assert needle in s;s=s.replace(needle,checks+needle);# On any failed controller guard, terminate only its authenticated snapshot process.
s=s.replace('native=None', '''native=None
import atexit
def cleanup_native():
 if native is None:return
 try:
  if (Path('/proc')/str(native)/'exe').resolve()==(out/'runtime/ds41-server').resolve():os.kill(native,signal.SIGTERM)
 except (OSError,ProcessLookupError):pass
atexit.register(cleanup_native)''')
(out/'control.py').write_text(s)
# Launcher monitoring adds finite tree lifetime and disk caps without changing native compute.
s='''import os,json,subprocess,time,signal,hashlib,shutil,resource,fcntl
from pathlib import Path
import sys
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/tools')
from gpu_lock import exclusive_gpu
from profile_clock import calibrate
out=Path(__file__).resolve().parent
pins=json.loads((out/'pins.json').read_text())
def pincheck():
 for f,h in pins.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
def descendants(pid):
 seen={pid};changed=True
 while changed:
  changed=False
  for p in Path('/proc').iterdir():
   if not p.name.isdigit():continue
   try:parent=int((p/'stat').read_text().rsplit(')',1)[1].split()[1])
   except (OSError,ValueError,IndexError):continue
   if parent in seen and int(p.name)not in seen:seen.add(int(p.name));changed=True
 return seen
pincheck();assert not(out/'launcher-result.json').exists(),'one-shot output already terminal'
soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE);assert hard>=524288;resource.setrlimit(resource.RLIMIT_NOFILE,(524288,hard));assert resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]==resource.RLIM_INFINITY
sdk=Path('/home/llm-server/.cache/ds41-sdk-attach-7.14');env={k:v for k,v in os.environ.items()if not k.startswith(('LUCE_','GGML_','DS41_','ROCP','HSA_TOOLS','ATT_','KOKKOS_TOOLS'))and k not in ['LD_PRELOAD','LD_AUDIT']};env.update(json.loads((out/'baseline-environment.json').read_text()));env.update(LD_LIBRARY_PATH=str(out/'runtime')+':/opt/rocm/lib:'+str(sdk/'lib'),OMP_NUM_THREADS='32',OPENBLAS_NUM_THREADS='32',MKL_NUM_THREADS='32')
assert 'LUCE_DS41_HC_F32_RMS_DOT'not in env
native=json.loads((out/'native-command.json').read_text());command=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','handle SIGPIPE nostop noprint pass','-ex','handle SIGTERM nostop noprint pass','-ex','run','-ex','sharedlibrary','-ex','thread apply all bt','--args','/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--kernel-trace','--hip-trace','--marker-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'sdk'),'--output-file','cohort-prefill128k4','--']+native
with Path('/home/llm-server/llm-lab/run/suite.lock').open('a') as suite, exclusive_gpu(inherit=True):
 fcntl.flock(suite,fcntl.LOCK_EX|fcntl.LOCK_NB)
 pincheck();assert not(out/'launch-state.json').exists(),'one-shot already started';assert shutil.disk_usage(out).free>=32*2**30
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:assert (p/'exe').resolve()!=Path(native[0]),'snapshot already live'
  except OSError:pass
 calibrate(out/'launch-clock.json');(out/'launch-receipt.json').write_text(json.dumps({'command':command,'environment':{k:v for k,v in env.items()if k.startswith(('LUCE_','GGML_','DS41_'))or k in ['LD_LIBRARY_PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},'scope':'Instrumented attribution only, not untracedTPS','total_deadline_s':3000,'artifact_cap_bytes':20*2**30,'free_floor_bytes':32*2**30},indent=2)+'\\n')
 start=time.monotonic();reason='normal';known=set()
 with(out/'server.log').open('w')as log:
  child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);(out/'launch-state.json').write_text(json.dumps({'pid':child.pid,'start_monotonic':start})+'\\n');print('START',child.pid,out,flush=True)
  try:
   while child.poll()is None:
    known|=descendants(child.pid)
    size=sum(p.stat().st_size for p in out.rglob('*')if p.is_file())
    if time.monotonic()-start>3000:reason='total deadline';break
    if not(out/'control-clock.json').exists() and time.monotonic()-start>900:reason='startup/readiness deadline';break
    if (out/'control-result.json').exists() and json.loads((out/'control-result.json').read_text()).get('returncode')!=0:reason='controller failed';break
    if size>=20*2**30:reason='artifact cap';break
    if shutil.disk_usage(out).free<32*2**30:reason='disk free floor';break
    time.sleep(2)
  finally:
   if child.poll()is None:
    known|=descendants(child.pid)
    for pid in sorted(known,reverse=True):
     try:os.kill(pid,signal.SIGTERM)
     except ProcessLookupError:pass
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:pass
    for pid in sorted(known,reverse=True):
     try:os.kill(pid,signal.SIGKILL)
     except ProcessLookupError:pass
   code=child.wait()
 pincheck();(out/'launcher-result.json').write_text(json.dumps({'returncode':code,'reason':reason,'wall_s':time.monotonic()-start,'pins_before_after_equal':True,'known_process_tree':sorted(known)})+'\\n');print('TERMINAL',code,reason,flush=True)
 assert code==0 and reason=='normal'
'''
# Tolerate SDK rename/unlink races only for individual file stats.
s=s.replace("size=sum(p.stat().st_size for p in out.rglob('*')if p.is_file())","""size=0
    for f in out.rglob('*'):
     try:
      if f.is_file():size+=f.stat().st_size
     except OSError:pass""")
# Always produce a terminal receipt on a failed pin/lock/setup gate as well.
head,body=s.split("pincheck();assert not(out/'launcher-result.json').exists()",1)
body="pincheck();assert not(out/'launcher-result.json').exists()"+body
s=head+'try:\n'+''.join(' '+line if line.strip()else line for line in body.splitlines(True))+"""except BaseException as exc:
 if not(out/'launcher-result.json').exists():
  (out/'launcher-result.json').write_text(json.dumps({'returncode':1,'reason':repr(exc),'known_process_tree':sorted(locals().get('known',set()))})+'\\n')
 raise
"""
(out/'launch.py').write_text(s)
# Preserve all authoritative baseline provenance pins; launcher rejects drift.
pins={str(out/'runtime'/n):h for n,h in receipt['pins'].items()};pins.update(receipt['source_pins'])
for f in out.iterdir():
 if f.is_file():pins[str(f)]=sha(f)
for f in (out/'expected-prompts').iterdir():pins[str(f)]=sha(f)
for f in [pathlib.Path('/opt/rocm/lib/libamdhip64.so.7'),pathlib.Path('/opt/rocm/lib/libhsa-runtime64.so.1'),pathlib.Path('/home/llm-server/.cache/ds41-sdk-attach-7.14/bin/rocprofv3')]:pins[str(f)]=sha(f)
for f in list(pathlib.Path('/home/llm-server/.cache/ds41-sdk-attach-7.14/lib').glob('librocprofiler-sdk*.so*'))+list(pathlib.Path('/home/llm-server/.cache/ds41-sdk-attach-7.14/lib/rocprofiler-sdk').glob('*.so*')):
 if f.is_file():pins[str(f)]=sha(f)
for f,h in pins.items():assert sha(pathlib.Path(f))==h,('baseline dependency drift',f)
(out/'pins.json').write_text(json.dumps(pins,indent=2)+'\n')
plan={'status':'PREPARED_ONLY_NOT_LAUNCHED','baseline':str(base),'frozen_runtime_pins':receipt['pins'],'native_argv':argv,'profile':['HIP API','kernels','ROCTX markers'],'excluded':['ATT','counters','gprofng','HCfusion','powerchanges','builds','modelcopies'],'ready_deadline_s':900,'request_deadline_s':1800,'total_process_tree_deadline_s':3000,'artifact_cap_GiB':20,'initial_and_runtime_free_floor_GiB':32,'free_bytes_at_prepare':shutil.disk_usage(out).free,'expected_wall':'roughly5minstartup +18–25mininstrumentedrequests +flush; caps are safety limits, not predicted performance','commands':[['python3',str(out/'launch.py')],['python3',str(out/'sample.py')],['python3',str(out/'control.py')]],'launch_independent_controller':True,'locks':['/home/llm-server/.cache/ds41-gpu.lock','/home/llm-server/llm-lab/run/suite.lock'],'no_automatic_retry':True}
(out/'PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
(out/'prelaunch.diff').write_text(''.join(difflib.unified_diff((base/'launch.py').read_text().splitlines(True),(out/'launch.py').read_text().splitlines(True),fromfile='baseline/launch.py',tofile='profile/launch.py'))+''.join(difflib.unified_diff((base/'control.py').read_text().splitlines(True),(out/'control.py').read_text().splitlines(True),fromfile='baseline/control.py',tofile='profile/control.py')))
for f in out.glob('*.py'):compile(f.read_text(),str(f),'exec')
print(out/'PLAN.json')
