#!/usr/bin/env python3
"""Intersect recorded all-wave non-EXEC intervals with decoded wait-stall spans.

Offline selected-SIMD diagnostic. Categories overlap; never sum them as wall
attribution or transfer them to global utilization. No wait producer inference.
"""
import argparse, collections, hashlib, json, pathlib
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('ui',type=pathlib.Path)
a=p.parse_args();root=a.ui.resolve();code=json.loads((root/'code.json').read_text())['code']
events=collections.defaultdict(collections.Counter);pins={};sites=collections.Counter();waves=0
for f in sorted(root.glob('se*wv*.json')):
 pins[f.name]=hashlib.sha256(f.read_bytes()).hexdigest();j=json.loads(f.read_text());w=j['wave'];waves+=1
 assert j['num_insts']==j['num_stitched'] and w['cu']==1 and w['simd']==0
 t=w['begin']
 for state,duration in w['timeline']:
  assert state in range(5) and duration>=0
  key='state'+str(state);events[t][key]+=1;events[t+duration][key]-=1;t+=duration
 assert t==w['end']
 mm=[x[0]+x[2] for x in w['instructions'] if 'wmma' in code[x[4]][0]]
 if mm:
  assert len(mm)==1152
  events[mm[0]]['matrix_lifetime']+=1;events[mm[-1]]['matrix_lifetime']-=1
 for x in w['instructions']:
  op=code[x[4]][0];start=x[0];end=start+x[2]
  assert w['begin']<=start<=end<=w['end']
  if not op.startswith(('s_wait','s_barrier')) or end==start:continue
  # SDK stall field, not dependency-exclusive service time. Mixed waits stay mixed.
  k='barrier' if op.startswith('s_barrier') else 'VMEM_and_LGKM_wait' if 'vmcnt' in op and 'lgkmcnt' in op else 'VMEM_wait' if 'vmcnt' in op else 'LGKM_wait' if 'lgkmcnt' in op else 'other_wait'
  key='wait:'+k;events[start][key]+=1;events[end][key]-=1;sites[(hex(code[x[4]][5]),op)]+=end-start
active=collections.Counter();totals=collections.Counter();last=min(events)
for t,delta in sorted(events.items()):
 dt=t-last;n=sum(v for k,v in active.items() if k.startswith('state'))
 if n:
  totals['sampled_resident_ticks']+=dt
  if active['matrix_lifetime']:totals['any_working_wave_matrix_lifetime_ticks']+=dt
  if not active['state2']:
   totals['no_EXEC_ticks']+=dt
   if active['matrix_lifetime']:totals['no_EXEC_inside_any_matrix_lifetime_ticks']+=dt
   else:totals['no_EXEC_outside_all_matrix_lifetimes_ticks']+=dt
   cats=[k[5:] for k,v in active.items() if k.startswith('wait:') and v]
   if cats:totals['no_EXEC_with_any_wait_stall_span']+=dt
   else:totals['no_EXEC_without_wait_stall_span']+=dt
   for k in cats:totals['no_EXEC_with_'+k]+=dt
 active.update(delta);assert all(v>=0 for v in active.values());last=t
assert not any(active.values()) and waves
assert totals['no_EXEC_ticks']==totals['no_EXEC_with_any_wait_stall_span']+totals['no_EXEC_without_wait_stall_span']
print(json.dumps({'scope':'selected CU1 SIMD0; categories overlap, stall spans are decoder fields, not unique causal service or device idle; no producer classification or tick-frequency conversion','source':str(root),'wave_count':waves,'wave_sha256':pins,'code_sha256':hashlib.sha256((root/'code.json').read_bytes()).hexdigest(),'timeline_and_event_closure_pass':True,'ticks':dict(totals),'fraction_of_no_EXEC':{k:v/totals['no_EXEC_ticks'] for k,v in totals.items() if k.startswith('no_EXEC_with')},'largest_summed_overlapping_stall_sites':[{'PC':pc,'op':op,'overlapping_stall_ticks':v} for (pc,op),v in sites.most_common(15)]},indent=2))
