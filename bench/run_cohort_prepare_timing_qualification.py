#!/usr/bin/env python3
"""One three-arm maintained qualification, no retries/profiling."""
import pathlib,json,hashlib,subprocess,fcntl,os,re,time,argparse
ap=argparse.ArgumentParser();ap.add_argument("--baseline-only",action="store_true");ap.add_argument("--remaining",action="store_true");args=ap.parse_args();assert not(args.baseline_only and args.remaining)
p=pathlib.Path.home()/'.cache/ds41-runs/cohort-prepare-timing-v1';plan=json.loads((p/'qualification-plan.json').read_text());sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
def check():
 for f,h in plan['pins'].items():assert sha(f)==h,f
check();out=p/'qualification-v1';out.mkdir(exist_ok=args.remaining);results=json.loads((out/'receipt.json').read_text())['arms']if args.remaining else []
if args.remaining:assert [r['name']for r in results]==['baseline-off'] and all(r['returncode']==0 for r in results)
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for arm in plan['arms']:
  if args.baseline_only and arm['name']!='baseline-off':continue
  if args.remaining and arm['name']=='baseline-off':continue
  check();env={k:v for k,v in os.environ.items()if k not in ['LD_PRELOAD','ROCPROFILER_PRELOAD_LIBRARIES','ROCP_TOOL_LIB','HSA_TOOLS_LIB']};env.update(arm['environment']);t0=time.monotonic()
  with(out/(arm['name']+'.log')).open('w')as f:
   child=subprocess.Popen(arm['command'],stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True);print('START',arm['name'],child.pid,flush=True);code=child.wait()
  rec={'name':arm['name'],'returncode':code,'wall_seconds':time.monotonic()-t0};results.append(rec);(out/'receipt.json').write_text(json.dumps({'arms':results,'pins':plan['pins']},indent=2)+'\n');check();print('TERMINAL',arm['name'],code,flush=True)
  text=(out/(arm['name']+'.log')).read_text();assert code==0 and 'exited normally'in text
  dump=pathlib.Path(env['DS41_COHORT_STATE_DUMP']);rec.update(state_bytes=dump.stat().st_size,state_sha256=sha(dump));assert rec['state_bytes']>0
  if arm['name']!='candidate-on':assert '[ds41-cohort-wall]'not in text and '[ds41-cohort-prepare]'not in text
 if args.baseline_only:
  (out/'receipt.json').write_text(json.dumps({'arms':results,'pins':plan['pins']},indent=2)+'\n');print('BASELINE ONLY PASS; candidate arms pending',flush=True);raise SystemExit(0)
 assert len({(r['state_bytes'],r['state_sha256'])for r in results})==1
 text=(out/'candidate-on.log').read_text();walls=[];groups=[]
 def fields(line):return dict(re.findall(r'(\w+)=([^ ]+)',line))
 for line in text.splitlines():
  if line.startswith('[ds41-cohort-wall]'):walls.append(fields(line))
  if line.startswith('[ds41-cohort-prepare]'):groups.append(fields(line))
 assert walls and len(groups)==3*len(walls),(len(walls),len(groups))
 closure=[]
 for i,w in enumerate(walls):
  g=groups[i*3:i*3+3];assert [x['kind']for x in g]==['normal','kv_only','no_completed_graph'];assert sum(int(x['calls'])for x in g)==int(w['calls_prepare']);assert all(x['status']==w['status']for x in g);assert all(x['engine_accounting_valid']=='1'for x in g);outer=sum(float(x['outer_ms'])for x in g);macro=float(w['prepare_ms']);assert abs(outer-macro)<1+int(w['calls_prepare'])*.5,(outer,macro)
  closure.append({'status':w['status'],'calls':w['calls_prepare'],'macro_prepare_ms':macro,'summed_outer_ms':outer,'groups':g})
 assert any('partial'in w['status']for w in walls)and any(w['status']=='complete'for w in walls)
 result={'all3normal_exit':True,'fullstate_equal':True,'pins_unchanged':True,'off_no_summaries':True,'on_summaries_close':True,'arms':results,'cohorts':closure};(out/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');(out/'receipt.json').write_text(json.dumps({'arms':results,'pins':plan['pins']},indent=2)+'\n');print('PASS three arms/fullstate/timingclosure/status',flush=True)
