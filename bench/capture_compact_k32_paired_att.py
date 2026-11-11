#!/usr/bin/env python3
"""One reviewed first-generated-dispatch ATT diagnostic. No VM or rebuild."""
import pathlib,json,hashlib,subprocess,os,time,signal,fcntl,re,threading,struct
p=pathlib.Path.home()/'.cache/ds41-runs/compact-k32-paired-host-v2';sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
out=p/'att-v2';out.mkdir(exist_ok=False);code=p/'production.hsaco';pins={str(f):sha(f)for f in [p/'fixture',p/'fixture.cpp',p/'reference.hsaco',p/'baseline.hsaco',code,pathlib.Path(__file__)]}
notes=(p.parent/'compact-k32-paired-v1/candidate-resource-notes.txt').read_text();symbol=re.search(r'\.name:\s+([^\n]+)',notes)[1].strip();trace_symbol=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-cxxfilt',symbol],text=True).strip()
libs={n:pathlib.Path(f).resolve()for n,f in [('HIP','/opt/rocm/lib/libamdhip64.so.7'),('HSA','/opt/rocm/lib/libhsa-runtime64.so.1'),('ggmlHIP',p/'libggml-hip.so.0'),('ggmlBASE',p/'libggml-base.so.0')]};pins.update({str(f):sha(f)for f in libs.values()})
sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';provider=p.parent/'iq2-gu-att/provider';aql=p.parent/'prefill-gu-counters/provider'
for f in [sdk/'bin/rocprofv3',provider/'librocprof-trace-decoder.so',aql/'libhsa-amd-aqlprofile64.so',sdk/'lib/librocprofiler-sdk.so.1',sdk/'lib/rocprofiler-sdk/librocprofiler-sdk-tool.so.1',sdk/'lib/librocprofiler-sdk-roctx.so.1']:
 pins[str(f)]=sha(f)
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
cmd=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','run','-ex','thread apply all bt','-ex','info sharedlibrary','--args','/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--att','true','--att-library-path',str(provider),'--att-target-cu','1','--att-simd-select','0','--att-buffer-size','67108864','--att-shader-engine-mask','1','--kernel-include-regex','^'+re.escape(trace_symbol)+'$','--kernel-iteration-range','258','--kernel-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'capture'),'--output-file','compact-k32-paired','--',str(p/'fixture'),'128']
env={k:v for k,v in os.environ.items()if not k.startswith(('ROCP','ATT_','HSA_TOOLS','GGML_','LUCE_','DS41_','KOKKOS_TOOLS'))and k not in ['LD_PRELOAD','LD_AUDIT']};env.update(LD_LIBRARY_PATH=':'.join(map(str,[p,pathlib.Path('/opt/rocm/lib'),provider,aql,sdk/'lib'])),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
(out/'plan.json').write_text(json.dumps({'command':cmd,'pins':pins,'environment':{k:env[k]for k in ['LD_LIBRARY_PATH','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},'deadline_s':180,'kill_grace_s':5,'scope':'One unchanged pairedK32 hidden-output dispatch, matching ordinal258 at256th candidate warm call following two initialF32/hidden numerical calls; diagnostic not performance','ATT':{'per_kernel_matching_ordinal':258,'exact_symbol':symbol,'SDK_demangled_filter':trace_symbol,'target_CU':1,'SIMD_select':0,'shader_engine_mask':1,'buffer_bytes':67108864,'expected_complete_wave_WMMA':5120,'expected_barriers_per_complete_wave':337,'frequency':'unknown; rawticks only'},'IREE_runtime_VM_used':False,'SDK_used':True},indent=2)+'\n')
try:
 with(pathlib.Path('/home/llm-server/llm-lab/run/suite.lock')).open('a')as suite,(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as gpu:
  fcntl.flock(suite,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);pincheck();t0=time.monotonic();known=set();native_maps_pass=False;reason='normal';thread=threading.Thread(target=sample);thread.start()
  try:
   with(out/'gdb.log').open('w')as log:
    child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print('START',child.pid,out,flush=True)
    try:
     while child.poll()is None:
      known|=descendants(child.pid);text=(out/'gdb.log').read_text(errors='replace');match_pid=None
      for pid in known:
       try:
        if(pathlib.Path('/proc')/str(pid)/'exe').resolve()==(p/'fixture').resolve():match_pid=pid
       except OSError:pass
      if not native_maps_pass and match_pid and 'IMMUTABLE_ROUTED pointer_arrays_formats exact1'in text:
       maps=(pathlib.Path('/proc')/str(match_pid)/'maps').read_text();(out/'actual-loaded-maps.txt').write_text(maps)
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
  text=(out/'gdb.log').read_text();assert 'exited normally'in text and 'PASS canonical/cached/pairedK32 IQ2 GU'in text;assert text.count('IMMUTABLE_ROUTED pointer_arrays_formats exact1')==2;assert text.count('WINDOW phasetiming')==8

 # Host timing output is retained only as fixture execution evidence; never a new performance result.
 import csv
 rows=list(csv.DictReader((out/'capture/compact-k32-paired_kernel_trace.csv').open()));matches=[x for x in rows if x['Kernel_Name']==trace_symbol];assert len(matches)>258;matches.sort(key=lambda x:int(x['Dispatch_Id']))
 ui=[d for d in (out/'capture').glob('ui_output*_dispatch_*')if d.is_dir()];assert len(ui)==1;assert int(re.search(r'_dispatch_(\d+)',ui[0].name).group(1))==int(matches[257]['Dispatch_Id'])
 raw=list((out/'capture').glob('*.att'));assert len(raw)==1 and raw[0].stat().st_size<67108864
 objects=list((out/'capture').glob('*code_object*.out'));assert sum(sha(f)==sha(code)for f in objects)==1
 (out/'selection-closure.json').write_text(json.dumps({'selected_matching_dispatch_id':matches[257]['Dispatch_Id'],'matching_calls':len(matches),'raw_files':{str(f):f.stat().st_size for f in raw},'selected_HSACO_sha256':sha(code),'codeobject_match_count':1,'wave_integrity':'PENDING_OFFLINE_ENTRY_END_WMMA5120_BARRIER337_TIMESTAMP_SCOPE_CHECK','instrumented_timing_not_performance':True},indent=2)+'\n')
except BaseException as exc:
 if not(out/'run-result.json').exists():
  (out/'run-result.json').write_text(json.dumps({'exit':locals().get('rc',1),'failure':repr(exc),'known_process_tree':sorted(locals().get('known',set())),'native_maps_pass':locals().get('native_maps_pass',False),'telemetry_errors':errors},indent=2)+'\n')
 raise
