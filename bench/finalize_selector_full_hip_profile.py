#!/usr/bin/env python3
"""Terminal-only offline workload/identity/telemetry receipt; no SDK parsing."""
import argparse,collections,hashlib,json,pathlib,statistics
ap=argparse.ArgumentParser();ap.add_argument('artifact',type=pathlib.Path);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();p=a.artifact;sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();pins=json.load(open(p/'pins.json'))
assert all(sha(f)==h for f,h in pins.items());launch=json.load(open(p/'launcher-result.json'));control=json.load(open(p/'control-result.json'));assert launch['returncode']==control['returncode']==0 and launch['reason']=='normal';assert 'exited normally'in(p/'server.log').read_text();assert not(pathlib.Path('/proc')/str(control['native_pid'])).exists()
s=json.load(open(p/'control128k/summary.json'));assert s['accepted'] and s['all_prompts_fresh'] and s['prefill_fresh_tokens']==524288 and s['prefill_cached_tokens']==0;assert len(s['results'])==4
for i,r in enumerate(s['results']):
 assert r['actual_prompt_tokens']==r['prefilled_tokens']==131072 and r['cached_prefix_tokens']==0 and r['uncached_prompt']
 assert json.load(open(p/f'control128k/prompt-{i}.json'))==json.load(open(p/f'expected-prompts/prompt-{i}.json'))
for f,h in json.load(open(p/'native-runtime-map-pins.json')).items():assert sha(f)==h
xs=[json.loads(l)for l in open(p/'control128k/telemetry.jsonl')];spans=[]
for x in xs:
 b=x['metrics']['backend'];reason=b['memory']['reason']
 if not spans or spans[-1]['reason']!=reason:spans.append({'reason':reason,'first_elapsed_s':x['elapsed_s'],'last_elapsed_s':x['elapsed_s'],'samples':0,'max_PSI_avg10':0.0})
 q=spans[-1];q['last_elapsed_s']=x['elapsed_s'];q['samples']+=1;q['max_PSI_avg10']=max(q['max_PSI_avg10'],b['memory']['some_avg10'])
bs=[x['metrics']['backend']for x in xs];baseline_keys=['demand_loaded_bytes','demand_loaded_groups','demand_wait_count','demand_wait_ns','missing_groups','reclaimed_bytes','reloaded_bytes'];assert all(b['baseline']['ready']and b['baseline']['total_groups']==7680 and all(b['baseline'][k]==0 for k in baseline_keys)for b in bs)
base=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1');metrics={}
for name,root in [('profile',p),('untraced_baseline',base)]:
 metrics[name]={}
 for phase in ['initial','final']:
  d=json.load(open(root/f'{phase}-metrics.json'));metrics[name][phase]={'backend':d['backend'],'process':d.get('memory',{}).get('process',{}),'input_sha256':sha(root/f'{phase}-metrics.json')}
a0=min(r['request_started_monotonic']for r in s['results']);a1=max(r['request_started_monotonic']+r['wall_s']for r in s['results']);ps=[json.loads(l)for l in open(p/'process-gpu-samples.jsonl')];ps=[r for r in ps if a0<=r['monotonic_ns']/1e9<=a1];native={}
for k in sorted({k for r in ps for k in r['files']}):
 if not any(t in k for t in ['gpu_busy_percent','freq1_input','power1_average']):continue
 v=[float(r['files'][k].strip())for r in ps if k in r['files']and r['files'][k].strip().isdigit()]
 if v:native[k]={'n':len(v),'min':min(v),'median':statistics.median(v),'max':max(v)}
files=[p/'pins.json',p/'launcher-result.json',p/'control-result.json',p/'server.log',p/'native-maps.txt',p/'native-runtime-map-pins.json',p/'control128k/summary.json',p/'control128k/telemetry.jsonl',p/'process-gpu-samples.jsonl']+list((p/'sdk').glob('*.csv'))
result={'scope':'Finalized instrumented actual-model4x128K allocation profile; not untraced performance, not causal comparison','identity_workload_gate':'PASS','original_sessions':{'launch':29820,'controller':76568,'sampler':22748,'all_terminal_exit':0},'launcher':launch,'controller':control,'snapshot_pins':pins,'native_runtime_map_pins':json.load(open(p/'native-runtime-map-pins.json')),'fresh_tokens':524288,'cached_tokens':0,'HTTP_profile_wall_s':s['prefill_shared_wall_s'],'HTTP_profile_fresh_tokens_per_s':524288/s['prefill_shared_wall_s'],'request_monotonic_start_s':a0,'request_monotonic_end_s':a1,'telemetry_samples':len(xs),'memory_reason_counts':dict(collections.Counter(b['memory']['reason']for b in bs)),'memory_reason_spans':spans,'max_PSI_avg10':max(b['memory']['some_avg10']for b in bs),'max_swap_bytes':max(b['memory']['process_swap_bytes']for b in bs),'baseline_zero_demand_wait_reload_reclaim_throughout':True,'max_hot_versions':max(b['owner']['hot_versions']for b in bs),'max_optional_physical_bytes':max(b['owner']['optional_physical_bytes']for b in bs),'initial_final_metrics':metrics,'native_sysfs_scope':{'sample_count':len(ps),'first_monotonic_ns':ps[0]['monotonic_ns'],'last_monotonic_ns':ps[-1]['monotonic_ns'],'values':native,'CPU_core_power':'not captured; no14W assertion'},'artifact_bytes':sum(f.stat().st_size for f in p.rglob('*')if f.is_file()),'input_sha256':{str(f):sha(f)for f in files},'limitations':['Memory/policy paths differ despite identical config and runtime; severe samples and different hot roster prevent clean performance attribution.','No claim that SDK buffers caused pressure or lower clocks.','Native hwmon fields are sparse smoothed measurements, not kernel-specific power/clocks.','No per-stage inference from profiled wall before finalized kernel/API/marker analysis.','No automatic retry, newGPUrun or settings change.']}
a.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k]for k in ['identity_workload_gate','HTTP_profile_wall_s','memory_reason_counts','max_PSI_avg10','max_swap_bytes','max_hot_versions','native_sysfs_scope']},indent=2))
