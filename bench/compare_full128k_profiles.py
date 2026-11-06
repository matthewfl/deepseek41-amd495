#!/usr/bin/env python3
"""Compare finalized JSON analyses only; never reads growing SDK CSVs or launches work."""
import argparse,collections,hashlib,json,pathlib,re,statistics

ATTENTION={'attention','attention_Qpack','attention_QK','attention_softmax','attention_PV','attention_fused','attention_inverseRoPE'}
def read(p):return json.loads(p.read_text())
def workload(summary):
 rows=summary['results']
 assert summary['accepted'] is True and len(rows)==4
 assert all(r['actual_prompt_tokens']==131072 and r['prefilled_tokens']==131072 and
            r['cached_prefix_tokens']==0 and r['uncached_prompt'] is True for r in rows)
 assert sum(r['prefilled_tokens'] for r in rows)==524288
 return {'streams':4,'fresh_tokens':524288,'tokens_per_stream':131072,'cached_tokens':0}
def group(name):return 'attention_total' if name in ATTENTION else name

def load(root):
 for name in ['launcher-result.json','control-result.json']:
  assert read(root/name)['returncode']==0, f'{root}: nonterminal/failed {name}'
 assert not (root/'invalid-path.json').exists()
 control=read(root/'control-result.json');pid=control.get('native_pid')
 if pid:
  exe=pathlib.Path(f'/proc/{pid}/exe')
  try:assert exe.resolve(strict=True)!=(root/'runtime/ds41-server').resolve(), 'native still live'
  except FileNotFoundError:pass
 w=workload(read(root/'control128k/summary.json'))
 launch=read(root/'launch-receipt.json');cmd=launch['command']
 assert '--kernel-trace' in cmd and '--marker-trace' in cmd
 assert '--hip-trace' not in cmd and not any('gprofng' in str(x) for x in cmd)
 text=(root/'server.log').read_text(errors='replace')
 assert '[ds41-prefill-cohort] formed=1 members=4' in text
 assert 'selected_rows=2048 ' in text
 assert not any(x in text for x in ['fallback=preflight_ordinary512','fallback=ordinary512','[ds41-prefill-cohort] formed=0'])
 assert all('selected_rows=2048 ' in line for line in text.splitlines() if '[ds41-prefill-preflight]' in line and 'selected_rows=' in line)
 analysis=read(root/'analysis.json');bands=read(root/'band-analysis.json')
 assert bands['http_streams']==4 and bands['closure'], 'missing band closure receipt'
 assert all(bands['closure'][k]==0 for k in ['host_partition_minus_http_ns','phase_gpu_minus_whole_ns','band_gpu_minus_whole_ns']), 'interval partition does not close'
 families={k:float(v['union_s']) for k,v in analysis['families'].items()}
 stages=collections.Counter()
 for k,v in families.items():stages[group(k)]+=v
 initial=read(root/'initial-metrics.json');final=read(root/'final-metrics.json')
 def routes(x):return x.get('backend',{}).get('owner',{}).get('route_observations',{})
 r0,r1=routes(initial),routes(final);route={}
 for k in ['total','native']:
  if k in r0 and k in r1:route[k]=r1[k]-r0[k]
 if route.get('total'):route['native_fraction']=route.get('native',0)/route['total']
 route['scope']=r1.get('scope','unavailable')
 # Source/allocator environment differences are evidence, not normalization corrections.
 env=launch.get('environment',{})
 backing=[line for line in text.splitlines() if re.search(r'mapped|fallback|arena|baseline_ready|baseline-ready|VmSwap',line,re.I)]
 sample={};offset=analysis['clock']['translation_offset_ns']
 for name in ['process-gpu-samples.jsonl','gpu-metrics-window.jsonl']:
  path=root/name
  if not path.exists():continue
  values=collections.defaultdict(list);n=0;sample_times=[]
  for line in path.open():
   x=json.loads(line);t=x.get('monotonic_ns',0)+offset
   if not analysis['begin_ns']<=t<=analysis['end_ns']:continue
   n+=1;sample_times.append(t)
   for k in ['socket_mw','gfx_mw','core_mw','gfx_mhz']:
    if isinstance(x.get(k),(int,float)):values[k].append(x[k])
   for k,v in x.get('sysfs',{}).items():
    try:values[k].append(float(v))
    except (TypeError,ValueError):pass
  sample[name]={'samples':n,'first_timestamp_ns':min(sample_times) if sample_times else None,'last_timestamp_ns':max(sample_times) if sample_times else None,'values':{k:{'median':statistics.median(v),'min':min(v),'max':max(v)} for k,v in values.items() if v}}
 return {'artifact':str(root),'workload':w,'wall_s':analysis['wall_s'],'aggregate_fresh_tps':analysis['aggregate_fresh_tps'],
  'gpu_union_s':analysis['gpu_interval_union_s'],'outside_kernel_union_s':analysis['gpu_uncovered_wall_s'],
  'stages_union_s':dict(stages),'families_union_s':families,'route_committed_delta':route,
  'snapshot':read(root/'snapshot-receipt.json'),'environment':env,'config_sha256':hashlib.sha256((root/'server.toml').read_bytes()).hexdigest(),
  'clock':{k:analysis['clock'].get(k) for k in ['translation_offset_ns','boundary_uncertainty_ns']},
  'process_limits':read(root/'process-limits.json') if (root/'process-limits.json').exists() else read(root/'launcher-limits.json') if (root/'launcher-limits.json').exists() else None,
  'backing_log_matches':{'count':len(backing),'first':backing[:12],'last':backing[-12:]},'telemetry':sample,
  'requested_bands':bands.get('requested_band_summary',{}),'band_closure':bands['closure'],'top_kernels':analysis.get('top_kernels',[])}

def compare(old,new):
 assert old['workload']==new['workload'] and old['config_sha256']==new['config_sha256']
 names=sorted(set(old['stages_union_s'])|set(new['stages_union_s']))
 return {'scope':'Finalized matched-workload instrumented profiles; multi-change comparison, not isolated causal speedup.',
 'old':old,'new':new,'speedup':old['wall_s']/new['wall_s'],
 'stage_changes':{k:{'old_s':old['stages_union_s'].get(k,0),'new_s':new['stages_union_s'].get(k,0),
 'saved_s':old['stages_union_s'].get(k,0)-new['stages_union_s'].get(k,0)} for k in names},
 'environment_changes':{k:[old['environment'].get(k),new['environment'].get(k)] for k in sorted(set(old['environment'])|set(new['environment'])) if old['environment'].get(k)!=new['environment'].get(k)},
 'limitations':['Family unions can overlap each other: do not add them as global GPU union; summed family savings are attribution descriptors, not causal wall savings.',
 'Committed journal native fraction is not every routed FFN operation or full forward format mix. Different tokens/routes and active versions may change work.',
 'Kernel absence includes CPU submission and untraced copies/SDMA, not GPU-global idle.',
 'Clock and telemetry sample windows/coverage differ; averages or sampled power are not causal corrections.',
 'Backing/allocator log changes and DSO hashes must be reviewed; same configuration does not prove identical physical memory placement.',
 'No same-binary repeat or isolated ablation: improvements cannot be assigned uniquely to packet, indexer, or output-A changes.']}

def selftest():
 r={'actual_prompt_tokens':131072,'prefilled_tokens':131072,'cached_prefix_tokens':0,'uncached_prompt':True}
 assert workload({'accepted':True,'results':[r]*4})['fresh_tokens']==524288
 try:workload({'accepted':True,'results':[dict(r,cached_prefix_tokens=1)]*4})
 except AssertionError:pass
 else:raise AssertionError('cached work accepted')
 assert all(group(k)=='attention_total' for k in ['attention_PV','attention_fused','attention_inverseRoPE'])
 assert group('indexer')=='indexer'
 print('PASS exact workload/cached rejection/family grouping')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--old',type=pathlib.Path);p.add_argument('--new',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path);p.add_argument('--selftest',action='store_true');a=p.parse_args()
 if a.selftest:selftest()
 else:
  assert a.old and a.new and a.output
  result=compare(load(a.old.resolve()),load(a.new.resolve()))
  a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
