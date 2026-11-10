#!/usr/bin/env python3
"""ONE bounded two-case private GU run. No retries or source mutations."""
import pathlib,json,hashlib,fcntl,subprocess,os,threading,time,struct,re,argparse
ap=argparse.ArgumentParser();ap.add_argument("--run-after-root-ack",action="store_true");args=ap.parse_args();assert args.run_after_root_ack,"requires explicit root ack"
p=pathlib.Path.home()/'.cache/ds41-runs/iq2-cooperative-magnitudes-v6';plan=json.loads((p/'plan.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();pins={str(p/'fixture'):plan['binary_sha256'],**{str(p/n):h for n,h in plan['generated_hashes'].items()},str(p/'probe-hip-amdgcn-amd-amdhsa-gfx1151.out'):sha(p/'probe-hip-amdgcn-amd-amdhsa-gfx1151.out'),**plan['DSO_pins']}
assert plan['binary_sha256']=='233ddbe0352ee27454b2236317e95e4bdaf3ebcdb1f2bd37dc9bf7531e91a108'
assert plan['DSO_pins'][str(p/'libggml-hip.so.0')]=='02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c'
predeclared={'root_exception_commit':'69a50e8b','exception_recorded_before_timing':True,'scope':'ONE unchangedv6 q128 thenq341 iffirstcasepasses, noGPUsourcechanges','resource_exception':'256VGPRsamephysicalroundedclassasbaseline253; LDSsame55296; actual3scratchreloads/K64 measuredascompletecost insteadofassumedfailure','numerical_thresholds':'all original full F32/BF16hidden/CPUdecodedwords/FP64<=1e-9/finite/nonzero/poison/immutable checks unchanged','timing':'3secondswarmup/arm then2ABBArounds,eachwindow>=1sec,hiddenBF16endpoint/clamp10','followup_gate':'pooledmedianbaseline/candidate>=1.20 inBOTH q128andq341; pairedrounds/driftreported','pins':pins,'GPU_executed':False}
assert not (p/'timing-plan.json').exists();(p/'timing-plan.json').write_text(json.dumps(predeclared,indent=2)+'\n')

def pincheck():
 for f,h in pins.items():assert sha(pathlib.Path(f))==h
pincheck();records=[]
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for q in [128,341]:
  out=p/f'q{q}';out.mkdir(exist_ok=False);stop=threading.Event()
  def sample():
   with(out/'metrics.jsonl').open('w') as f:
    while not stop.is_set():
     a=time.monotonic_ns();b=pathlib.Path('/sys/class/drm/card0/device/gpu_metrics').read_bytes();z=time.monotonic_ns();assert len(b)==264 and struct.unpack_from('<HBB',b)==(264,3,0);f.write(json.dumps({'mono_begin_ns':a,'mono_end_ns':z,'raw_hex':b.hex(),'header':list(struct.unpack_from('<HBB',b)),'filter_us':struct.unpack_from('<I',b,256)[0]})+'\n');f.flush();stop.wait(max(0,.05-(time.monotonic_ns()-a)/1e9))
  cmd=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','start','-ex','info sharedlibrary','-ex','continue','--args',str(p/'fixture'),str(q)];env={k:v for k,v in os.environ.items() if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']};env['LD_LIBRARY_PATH']=str(p)+':/opt/rocm/lib';thread=threading.Thread(target=sample);thread.start()
  try:
   with(out/'gdb.log').open('w') as log,(out/'stdout-marks.jsonl').open('w') as marks:
    child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
    for line in child.stdout:marks.write(json.dumps({'mono_ns':time.monotonic_ns(),'line':line.rstrip('\n')})+'\n');marks.flush();log.write(line);log.flush()
    code=child.wait()
  finally:stop.set();thread.join()
  record={'queries':q,'command':cmd,'returncode':code,'pins':pins};records.append(record);(out/'run-receipt.json').write_text(json.dumps(record,indent=2)+'\n');print('q',q,'terminal',code,flush=True);pincheck()
  if code:break
  log=(out/'gdb.log').read_text();assert 'exited normally' in log and 'PASS canonical IQ2 GU' in log;assert log.count('hidden_phasebefore_timing')==1 and log.count('hidden_phaseafter_timing')==1;im=re.findall(r'IMMUTABLE (\w+) bytes(\d+) fnv1a64([0-9a-f]+) exact1',log);assert len(im)==14 and im[:7]==im[7:]
assert len(records)==2 and all(r['returncode']==0 for r in records);predeclared.update(GPU_executed=True,cases=records);(p/'run-receipt.json').write_text(json.dumps(predeclared,indent=2)+'\n');print('ALL terminal0; no automatic retry')
