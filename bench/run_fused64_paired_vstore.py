#!/usr/bin/env python3
"""Numerical-first frozen paired V-store discriminator; no retries or sweeps."""
import argparse,fcntl,hashlib,json,os,pathlib,re,statistics,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('artifact',type=pathlib.Path);a=ap.parse_args();p=a.artifact.resolve();j=json.loads((p/'plan.json').read_text());sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
def pins():
 for f,h in j['pins'].items():assert sha(f)==h,f
pins();env={k:v for k,v in os.environ.items()if not k.startswith(('ROCP','ATT_','HSA_TOOLS','GGML_','LUCE_','DS41_'))and k not in ['LD_PRELOAD','LD_AUDIT']};env.update(LD_LIBRARY_PATH=str(p)+':/opt/rocm/lib',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');result={'scope':j['scope'],'records':[]}
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for phase in ['numerical','timing']:
  log=p/(phase+'-gdb.log');assert not log.exists();cmd=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','start','-ex','info proc mappings','-ex','continue','-ex','thread apply all bt','--args',str(p/'fixture'),str(p/'baseline.hsaco'),str(p/'candidate.hsaco'),phase];start=time.monotonic()
  with log.open('w')as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
  text=log.read_text();rec={'phase':phase,'command':cmd,'exit':r.returncode,'seconds':time.monotonic()-start,'log_sha256':sha(log)};result['records'].append(rec);(p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(phase,r.returncode,flush=True);pins()
  assert r.returncode==0 and 'exited normally'in text and 'PASS paired V-store full masks/FP64/ownership checks'in text
  assert text.count('CASE_PASS')==8 and text.count('OUTPUT_PASS')==16 and text.count('spots32 NMSE')==8
  maps={}
  for name in ['libggml-base.so.0','libamdhip64.so','libhsa-runtime64.so']:
   paths={pathlib.Path(l.split()[-1]).resolve()for l in text.splitlines()if name in l and l.split()[-1].startswith('/')};assert paths
   for f in paths:assert str(f)in j['pins']and sha(f)==j['pins'][str(f)]
   maps[name]=sorted(map(str,paths))
  rec.update(pins_unchanged=True,actual_runtime_maps=maps,full_oracles_pass=True)
  if phase=='numerical':assert 'WINDOW'not in text
  else:
   cases=[]
   for raw in [128,0]:
    windows=[dict(arm=int(a),index=int(i),calls=int(n),total_ms=float(t),mean_ms=float(m))for a,i,n,t,m in re.findall(r'WINDOW phasetiming rows2048 raw'+str(raw)+r' arm(\d) index(\d+) calls(\d+) total_ms([0-9.e+-]+) mean_ms([0-9.e+-]+)',text)];assert len(windows)==8 and all(w['total_ms']>=1000 for w in windows)
    means=[statistics.mean(w['mean_ms']for w in windows if w['arm']==a)for a in [0,1]];rounds=[]
    for k in [0,1]:
     part=windows[k*4:k*4+4];assert [w['arm']for w in part]==[0,1,1,0];rounds.append(statistics.mean(w['mean_ms']for w in part if w['arm']==0)/statistics.mean(w['mean_ms']for w in part if w['arm']==1))
    cases.append({'raw':raw,'windows':windows,'baseline_ms':means[0],'candidate_ms':means[1],'speedup':means[0]/means[1],'round_speedups':rounds,'gate_PASS':means[0]/means[1]>=1.2 and all(v>1 for v in rounds)})
   rec['cases']=cases;rec['followup_gate_PASS']=all(c['gate_PASS']for c in cases);print('RESULT',[(c['raw'],c['speedup'])for c in cases],flush=True)
  (p/'run-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
