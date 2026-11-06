#!/usr/bin/env python3
"""Offline, selected CU/SIMD raw-tick comparison only."""
import pathlib,json,hashlib,collections,csv,re
p=pathlib.Path.home()/'.cache/ds41-runs/compact-k32-sequential-att-v1';c=p/'capture'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def stats(a):
 a=sorted(a)
 return {'min':a[0],'median':a[len(a)//2],'p90':a[int((len(a)-1)*.9)],'max':a[-1],'sum':sum(a)} if a else None
rows=list(csv.DictReader((c/'k32_kernel_trace.csv').open()));res=[]
expected_hashes={sha(pathlib.Path.home()/'.cache/ds41-runs/compact-k32-sequential-host-v1'/x) for x in ['baseline.hsaco','production.hsaco']}
objs={int(re.search(r'id_(\d+)',f.name)[1]):sha(f) for f in c.glob('*code_object*.out')}
for dispatch,role,n,stage in [(16,'baseline',5120,64),(17,'gate',2560,16),(18,'up',2560,16)]:
 ui=next(c.glob(f'ui_output*_dispatch_{dispatch}'));code=json.loads((ui/'code.json').read_text())['code']; waves=[];gaps=[];barriers=[];barrier_stall=[];events=[];ids=set();sent=0
 for f in ui.glob('se*.json'):
  j=json.loads(f.read_text());assert j['num_insts']==j['num_stitched'];w=j['wave'];ins=w['instructions'];ops=[code[x[4]][0] for x in ins];ids.update(code[x[4]][4] for x in ins)
  assert ops[0].startswith('s_load') and ops[-1]=='s_endpgm'
  mma=[x[0]+x[2] for x,o in zip(ins,ops) if 'wmma' in o]
  events.extend([(w['begin'],1),(w['end'],-1)])
  if not mma:sent+=1;continue
  assert len(mma)==n,(f,len(mma))
  gaps.extend(mma[k]-mma[k-1] for k in range(stage,n,stage))
  b=[x for x,o in zip(ins,ops) if 'barrier' in o];barriers.append(len(b));barrier_stall.extend(x[2] for x in b)
  waves.append({'file':f.name,'begin':w['begin'],'end':w['end'],'duration':w['end']-w['begin'],'WMMA':len(mma)})
 assert waves and all(objs[i] in expected_hashes for i in ids)
 cur=peak=0
 for t,d in sorted(events,key=lambda x:(x[0],x[1])):cur+=d;peak=max(peak,cur)
 row=next(x for x in rows if int(x['Dispatch_Id'])==dispatch)
 res.append({'role':role,'dispatch':dispatch,'kernel':row['Kernel_Name'],'code_object_hashes':[objs[i] for i in ids],'complete_real_waves':len(waves),'complete_sentinel_waves':sent,'peak_recorded_resident_waves':peak,'real_wave_duration_raw_ticks':stats([w['duration'] for w in waves]),'K_stage_frontier_gap_raw_ticks':stats(gaps),'barriers_per_real_wave':stats(barriers),'barrier_stall_field_raw_ticks':stats(barrier_stall),'waves':waves})
raw={f.name:f.stat().st_size for f in c.glob('*.att')};assert len(raw)==3 and all(v<67108864 for v in raw.values())
log=(p/'capture-driver.log').read_text();assert 'PASS canonical/cached/K32sequential' in log
warnings=[x for x in log.splitlines() if re.search(r'overflow|truncat|dropped|unknown|unsupported',x,re.I)];assert not warnings,warnings
maps=(p/'loaded-runtime-maps.txt').read_text();assert '/opt/rocm/lib/libamdhip64.so.7.2.53211' in maps and '/opt/rocm/lib/libhsa-runtime64.so.1.18.0' in maps
out={'scope':'One selected CU1/SIMD0. Raw ticks only; wave count does not prove CTA count. Stall fields overlap across waves; not wall fractions.','expected_dispatch_id_correction':'Plan guessed 4/5/6. Actual first matching baseline/GATE/UP are 16/17/18, verified from kernel trace. No rerun.','native_runtime_verified':True,'numerical_and_immutable_oracles':'PASS','raw_ATT_bytes':raw,'warnings':warnings,'dispatches':res}
(p/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
for r in res:print({k:v for k,v in r.items() if k not in ['waves','kernel','code_object_hashes']})
