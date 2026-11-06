#!/usr/bin/env python3
"""Bounded fixed-candidate numerical-first qualification under inherited GPU locks."""
import pathlib,json,hashlib,os,subprocess,signal,re,time,statistics
p=pathlib.Path.home()/'.cache/ds41-runs/q2-xor-module-host-v1';j=json.loads((p/'plan.json').read_text());sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
def pins():
 assert sha(p/'fixture')==j['binary_SHA256'], 'frozen host binary'
 for f,h in j['pins'].items():assert sha(f)==h,f
pins();env={k:v for k,v in os.environ.items()if not k.startswith(('LUCE_','GGML_','DS41_','ROCP','ATT_'))and k not in ['LD_PRELOAD','LD_AUDIT','HSA_TOOLS_LIB','HSA_TOOLS_LIB64']};env.update(LD_LIBRARY_PATH=str(p)+':/opt/rocm/lib',OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='16');records=[]
for mode in ['numerical','timing']:
 for q in j['q']:
  pins();cmd=['gdb','--return-child-result','-q','-batch','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 12','--args',str(p/'fixture'),str(q),str(p/'baseline.hsaco'),str(p/'candidate.hsaco'),mode];log=p/f'{mode}-q{q}-gdb.log';start=time.time()
  with log.open('w')as f:
   child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps({'mode':mode,'q':q,'pid':child.pid}),flush=True)
   try:rc=child.wait(timeout=120)
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    rc=124
  pins();text=log.read_text();rec={'mode':mode,'q':q,'returncode':rc,'seconds':time.time()-start,'log_SHA256':sha(log),'full_pass':f'PASS fixed_Q2_down q{q} mode{mode}'in text};records.append(rec);(p/'run-results.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(rec),flush=True);assert rc==0 and rec['full_pass'],'FAIL stop with no retry'
# No timing acceptance inferred from a single window or one route size.
summary=[]
for q in j['q']:
 s=(p/f'timing-q{q}-gdb.log').read_text();v=[(int(a),int(w),float(ms))for a,w,ms in re.findall(r'WINDOW phasetiming arm(\d) window(\d+) q\d+ calls\d+ total_ms[\d.]+ mean_ms([\d.eE+-]+)',s)];assert len(v)==8
 rounds=[]
 for rr in range(2):
  b=[ms for a,w,ms in v if w//4==rr and a==0];c=[ms for a,w,ms in v if w//4==rr and a==1];rounds.append({'baseline_mean_ms':statistics.mean(b),'candidate_mean_ms':statistics.mean(c),'speedup':statistics.mean(b)/statistics.mean(c)})
 b=[ms for a,w,ms in v if a==0];c=[ms for a,w,ms in v if a==1];ratio=statistics.mean(b)/statistics.mean(c);summary.append({'q':q,'rounds':rounds,'speedup':ratio,'predeclared_gate':ratio>=1.2 and all(x['speedup']>1 for x in rounds)})
(p/'timing-summary.json').write_text(json.dumps({'sizes':summary,'integration_gate':all(x['predeclared_gate']for x in summary),'not_claimed':'whole FFN or serving throughput'},indent=2)+'\n');print(json.dumps(summary),flush=True)
