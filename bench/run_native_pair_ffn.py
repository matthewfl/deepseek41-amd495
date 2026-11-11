#!/usr/bin/env python3
"""Numerical-first full-FFN ABBA screen; stop if heavy q128 fails materiality."""
import argparse,fcntl,hashlib,json,os,pathlib,re,signal,statistics,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('artifact',type=pathlib.Path);a=ap.parse_args();p=a.artifact.resolve();r=pathlib.Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();plan=json.loads((p/'plan.json').read_text());assert json.loads((p/'module-isolation.json').read_text())['PASS'];assert not(p/'ffn-execution.json').exists()
lease=(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);assert subprocess.run(['systemctl','--user','is-active','--quiet','ds41-server']).returncode!=0
payload=pathlib.Path.home()/'.cache/ds41-runs/prefill-native-big-payloads';manifest=json.loads((payload/'manifest.json').read_text());payload_pins={str(payload/v['output']):v['sha256']for v in manifest['components']};assert len(payload_pins)==288
for f,h in payload_pins.items():assert sha(pathlib.Path(f))==h
pins={**plan['pins'],**{str(f):sha(f)for arm in ['baseline','candidate']for f in (p/arm).glob('*.so.0')},**{str(p/('pipeline-'+str(n))):sha(p/('pipeline-'+str(n)))for n in [256,682,2048]}}
def checkpins():
 for f,h in pins.items():assert sha(pathlib.Path(f))==h,f
pre={'scope':'authentic48native heavy all-native routed FFN with synthetic activations, plus unused compact owners; numerical/reference split + captured replay then complete packed timing; not server throughput','pins':pins,'payload_pins':payload_pins,'screen_gate':'complete packed uniform FFN >=1.20x q128 andq341, positive bothABBArounds. q128 failure stops before q341. Complete native stage >=1.25x and sustained mixed-control still required before integration.','rounds':2,'event_repeats':7};(p/'ffn-pre-runtime.json').write_text(json.dumps(pre,indent=2)+'\n');records=[];summaries=[]
for rows in [256,682]:
 gold=None;group=[]
 for i,arm in enumerate(['baseline','candidate','candidate','baseline']*2):
  checkpins();d=p/f'heavy-{rows}-{i}-{arm}';d.mkdir(exist_ok=False);env={k:v for k,v in os.environ.items()if not k.startswith(('LUCE_','GGML_','DS41_','ROCP','ATT_'))and k not in ['LD_PRELOAD','LD_AUDIT','HSA_TOOLS_LIB','HSA_TOOLS_LIB64']};env.update(LD_LIBRARY_PATH=str(p/arm)+':/opt/rocm/lib',DS41_FFN_NATIVE_DIR=str(payload),DS41_NATIVE_HEAVY='1',DS41_FFN_EVENT_REPEATS='7',DS41_FFN_OUTPUT_DUMP=str(d/'final.bin'),DS41_NATIVE_HIDDEN_DUMP=str(d/'hidden.bin'),OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='16')
  if arm=='candidate':env['DS41_NATIVE_PAIR_REQUIRE_INIT']='1'
  cmd=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','start','-ex','info proc mappings','-ex','continue','-ex','thread apply all bt 12','--args',str(p/('pipeline-'+str(rows))),'--run'];t=time.monotonic()
  with(d/'gdb.log').open('w')as f:
   child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps({'rows':rows,'ordinal':i,'arm':arm,'pid':child.pid}),flush=True)
   try:rc=child.wait(timeout=120)
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    rc=124
  log=(d/'gdb.log').read_text();rec={'rows':rows,'ordinal':i,'arm':arm,'returncode':rc,'seconds':time.monotonic()-t,'log_sha256':sha(d/'gdb.log')};records.append(rec);(p/'ffn-execution.json').write_text(json.dumps(records,indent=2)+'\n');assert rc==0 and 'exited normally'in log and 'IMMUTABLE all_referenced_weights=1'in log,rec
  assert str(p/arm/'libggml-hip.so.0')in log and str(p/arm/'libggml-base.so.0')in log
  assert ('PAIR_TABLE_READY'in log)==(arm=='candidate');matches=re.findall(r'RESULT roster=(\S+).*?packed\d+_ms=([\d.]+).*?replay_NMSE=([\d.eE+-]+)',log);assert len(matches)==3,matches;rec['rosters']={k:float(v)for k,v,e in matches};assert all(float(e)<1e-10 for k,v,e in matches)
  hashes={name:sha(d/(name+'.bin'))for name in ['final','hidden']}
  if gold is None:gold=hashes
  assert hashes==gold,('full baseline candidate output mismatch',rec,hashes,gold)
  rec['full_final_hidden_baseline_bitexact']=True;rec['output_hashes']=hashes
  with(d/'FP64.log').open('w')as f:subprocess.run(['python3',str(r/'bench/check_native_raw_prefetch_spots.py'),str(d)],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
  rec['independent_FP64_spots_PASS']=True
  for name in ['final.bin','hidden.bin']:(d/name).unlink() # hashes retained; no redundant hundreds-of-MB dump copies
  checkpins();(p/'ffn-execution.json').write_text(json.dumps(records,indent=2)+'\n');group.append(rec);print(json.dumps(rec),flush=True)
 rr=[]
 for k in range(2):
  v=group[k*4:k*4+4];b=statistics.mean(x['rosters']['uniform']for x in v if x['arm']=='baseline');c=statistics.mean(x['rosters']['uniform']for x in v if x['arm']=='candidate');rr.append({'baseline_ms':b,'candidate_ms':c,'speedup':b/c})
 b=statistics.mean(x['rosters']['uniform']for x in group if x['arm']=='baseline');c=statistics.mean(x['rosters']['uniform']for x in group if x['arm']=='candidate');summary={'rows_per_member':rows,'native_uniform_q':rows/2,'baseline_ms':b,'candidate_ms':c,'speedup':b/c,'rounds':rr,'screen_gate_PASS':b/c>=1.20 and all(x['speedup']>1 for x in rr)};summaries.append(summary);(p/'ffn-summary.json').write_text(json.dumps({'sizes':summaries,'not_claimed':'sustained native stage rate, admission or server TPS'},indent=2)+'\n');print(json.dumps(summary),flush=True)
 if not summary['screen_gate_PASS']:break
for f,h in payload_pins.items():assert sha(pathlib.Path(f))==h
(p/'ffn-terminal.json').write_text(json.dumps({'normal':True,'payload_files_unchanged':288,'no_pending_GPU_children':True,'stop_reason':'q128 materiality gate failed; q341 not run'if len(summaries)==1 and not summaries[0]['screen_gate_PASS']else'heavy two-size screen complete; no integration authorization inferred'},indent=2)+'\n')
