#!/usr/bin/env python3
"""One fixed numerical gate, then conditional two-case ABBA; no retries."""
import pathlib,json,hashlib,fcntl,subprocess,os,re,statistics,time
p=pathlib.Path.home()/'.cache/ds41-runs/compact-k32-sequential-host-v1';plan=json.loads((p/'plan.json').read_text());pins={str(p/'fixture'):plan['binary_SHA256'],str(p/'fixture.cpp'):plan['source_SHA256'],**plan['modules'],**plan['DSOs']};sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
def checkpins():
 for f,h in pins.items():assert sha(f)==h,f
checkpins();records=[];env={k:v for k,v in os.environ.items()if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB','DS41_K32_NUMERICAL_ONLY']};env['LD_LIBRARY_PATH']=str(p)+':/opt/rocm/lib';result={'scope':'fixed current cached-selector versus K32 sequential complete GU','predeclared_gate':'at least1.20x each q128/q341, with both ABBA round directions positive','pins':pins,'records':records}
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for phase in ['numerical','timing']:
  for q in [128,341]:
   out=p/(phase+'-q'+str(q));out.mkdir(exist_ok=False);runenv=dict(env)
   if phase=='numerical':runenv['DS41_K32_NUMERICAL_ONLY']='1'
   cmd=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','info sharedlibrary','--args',str(p/'fixture'),str(q)];start=time.monotonic()
   with(out/'gdb.log').open('w')as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=runenv,timeout=130)
   text=(out/'gdb.log').read_text();rec={'phase':phase,'queries':q,'command':cmd,'returncode':r.returncode,'wall_seconds':time.monotonic()-start};records.append(rec);(p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(phase,q,'terminal',r.returncode,flush=True);checkpins()
   if r.returncode:raise SystemExit(r.returncode)
   assert 'exited normally' in text and 'PASS canonical/cached/K32sequential IQ2 GU' in text
   assert 'CHECK fresh_post_F32_gate_FP64qualified_exact1' in text and 'CHECK RAW_GATE FP64spots32' in text
   assert text.count('IMMUTABLE_ROUTED pointer_arrays_formats exact1')==2
   if phase=='numerical':assert 'BEGIN phasewarmup' not in text and 'WINDOW 'not in text
   else:
    ws=[{'arm':int(m[0]),'window':int(m[1]),'mean_ms':float(m[2])}for m in re.findall(r'WINDOW phasetiming arm(\d) window(\d+) queries\d+ launches\d+ elapsed_ms[0-9.]+ mean_ms([0-9.]+)',text)];assert len(ws)==8
    med=[statistics.mean([w['mean_ms']for w in ws if w['arm']==a])for a in [0,1]];pairs=[]
    for round in [0,1]:
     part=ws[round*4:round*4+4];pairs.append(statistics.mean([w['mean_ms']for w in part if w['arm']==0])/statistics.mean([w['mean_ms']for w in part if w['arm']==1]))
    rec.update(windows=ws,baseline_mean_ms=med[0],candidate_mean_ms=med[1],speedup=med[0]/med[1],round_speedups=pairs,gate_PASS=med[0]/med[1]>=1.20 and all(z>1 for z in pairs));print('RESULT',q,rec['speedup'],rec['round_speedups'],flush=True)
   (p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
result['both_case_followup_gate_PASS']=all(r['gate_PASS']for r in records if r['phase']=='timing');(p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print('ALL terminal, followup gate',result['both_case_followup_gate_PASS'],flush=True)
