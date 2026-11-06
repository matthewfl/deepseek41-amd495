#!/usr/bin/env python3
"""Bounded complete-prefix-wave inventory; rejected full capture stays rejected."""
import pathlib,json,collections,statistics,csv,hashlib,subprocess
p=pathlib.Path.home()/'.cache/ds41-runs/current-indexer-att-plan-v1';ui=next((p/'capture').glob('ui_output*'));code=json.load(open(ui/'code.json'))['code'];counts=json.load(open(p/'complete-wave-counts.json'));hist=collections.Counter();bad=collections.Counter();accepted=[];gaps={'within_head':[],'head_boundary':[]};waits=collections.defaultdict(lambda:{'hits':0,'stall':0,'links':collections.Counter()});PCcount=collections.Counter();timestampbad=collections.Counter()
for f in sorted(ui.glob('se*wv*.json')):
 d=json.load(open(f));w=d['wave'];ins=w['instructions'];decoded=[code[x[4]] for x in ins];wm=[x for x in ins if 'v_wmma_'in code[x[4]][0]]
 if not(decoded and decoded[0][5]==0xbea00 and decoded[-1][0].strip()=='s_endpgm' and len(wm)==512 and all(x[4]==15 and 0xbea00<=x[5]<0xbf710 for x in decoded)):continue
 issues=[x[0]+x[2]for x in ins];why=[]
 if any(b<a for a,b in zip(issues,issues[1:])):why.append('issue_not_monotonic')
 if any(x[2]<0 or x[3]<0 for x in ins):why.append('negative_stall_duration')
 if ins[0][0]<w['begin']or issues[-1]>w['end']:why.append('instructions_outside_wave_interval')
 if w['end']-w['begin']!=d['duration']:why.append('duration_mismatch')
 if w['simd']!=0:why.append('wrong_SIMD')
 if why:
  timestampbad.update(why);continue
 accepted.append({'file':f.name,'begin':w['begin'],'end':w['end'],'cu':w['cu'],'simd':w['simd'],'slot':w['slot']})
 for n,(a,b)in enumerate(zip(wm,wm[1:])):gaps['head_boundary'if n%16==15 else'within_head'].append((b[0]+b[2])-(a[0]+a[2]))
 links={i:v for i,v in w.get('waitcnt',[])}
 for x in ins:
  op=code[x[4]][0];PCcount[x[4]]+=1
  if op.startswith('s_wait'):
   z=waits[x[4]];z['hits']+=1;z['stall']+=x[2]
   # Link entries are static code indices; not independent latency attribution.
   for producer,_ in links.get(x[4],[]):z['links'][code[producer][0]]+=1
assert len(accepted)==772 and not timestampbad
summary={k:{'n':len(v),'min':min(v),'median':statistics.median(v),'p90':sorted(v)[int(.9*(len(v)-1))],'p99':sorted(v)[int(.99*(len(v)-1))],'max':max(v)}for k,v in gaps.items()}
top=[{'PC':hex(code[i][5]),'instruction':code[i][0],'hits':v['hits'],'raw_stall_sum':v['stall'],'raw_stall_per_hit':v['stall']/v['hits'],'producer_links':dict(v['links'])}for i,v in sorted(waits.items(),key=lambda x:x[1]['stall'],reverse=True)[:12]]
rows=list(csv.DictReader(open(p/'capture/current-indexer_kernel_trace.csv')));hits=[r for r in rows if 'ds4_indexer_score_wmma_m32_prefill_kernel<true, true, false>'in r['Kernel_Name']];assert len(hits)==2 and hits[1]['Dispatch_Id']=='626'
raw=next((p/'capture').glob('*.att'));log=(p/'gdb.log').read_text();assert 'Wave incomplete: The trace was cutoff before all waves ended.'in log and raw.stat().st_size>0.95*67108864
repo=pathlib.Path.home()/'.cache/ds41-tools/rocm-systems';src='projects/rocprofiler-sdk/source/docs/api-reference/thread_trace.rst';doc=subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+src]).decode();line=next(x for x in doc.splitlines()if x.startswith('- ROCPROFILER_THREAD_TRACE_PARAMETER_SIMD_SELECT:'))
result={'full_capture_integrity':'REJECTED buffer cutoff; normal execution/numerical gates do not qualify dispatch-complete ATT','raw_bytes':raw.stat().st_size,'all_waves':counts['observed_wave_files'],'independently_complete_prefix_waves':len(accepted),'incomplete':10,'wave_native_WMMA':512,'instruction_count_sanity_caveat':counts['stitch_metadata_caveat'],'timestamp_consistency_failures':dict(timestampbad),'sample_cu_histogram':dict(collections.Counter(x['cu']for x in accepted)),'sample_simd_histogram':dict(collections.Counter(x['simd']for x in accepted)),'SIMD_source':{'path':src,'cached_source_line':line,'version_qualification':'Cached HEAD source plus installedCLI documentation and observedSIMD0 agree; not claiming exact installed sourceversion'},'perwave_successor_issue_delta_raw_ticks':summary,'largest_wait_sites_complete_prefix_only':top,'complete_prefix_waves':accepted,'scope':'Only independently complete prefix waves. Head loop16nativeWMMA,32heads; issue=time+stall. No full-dispatch tail, population coverage, occupancy/globalbusy, tick-to-cycle or performance-gain claim. Per-PC stall sums are overlapping diagnostic fields, not wall time or causally additive latency.','pins':{str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in [p/'plan.json',p/'gdb.log',raw,ui/'code.json',p/'complete-wave-counts.json']}}
(p/'prefix-analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k]for k in ['full_capture_integrity','all_waves','independently_complete_prefix_waves','timestamp_consistency_failures','sample_cu_histogram','sample_simd_histogram','perwave_successor_issue_delta_raw_ticks']},indent=2));print(json.dumps(top[:4],indent=2))
