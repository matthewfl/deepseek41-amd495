#!/usr/bin/env python3
"""Offline, selected CU/SIMD raw-tick comparison only."""
import pathlib,json,hashlib,collections,csv,re
p=pathlib.Path.home()/'.cache/ds41-runs/q2-xor-q341-att-v1';c=p/'capture'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def stats(a):
 a=sorted(a)
 return {'min':a[0],'median':a[len(a)//2],'p90':a[int((len(a)-1)*.9)],'max':a[-1],'sum':sum(a)} if a else None
rows=list(csv.DictReader((c/'q2-xor_kernel_trace.csv').open()));res=[]
expected_hashes={sha(pathlib.Path.home()/'.cache/ds41-runs/q2-xor-module-host-v1'/x) for x in ['baseline.hsaco','candidate.hsaco']}
objs={int(re.search(r'id_(\d+)',f.name)[1]):sha(f) for f in c.glob('*code_object*.out')}
for dispatch,role,n,stage in [(12,'baseline',1152,32),(13,'candidate',1152,32)]:
 ui=next(c.glob(f'ui_output*_dispatch_{dispatch}'));code=json.loads((ui/'code.json').read_text())['code']; waves=[];gaps=[];barriers=[];barrier_stall=[];events=[];real_events=[];ids=set();sent=0;mix=collections.Counter();stalls=collections.Counter();perwave=[]
 for f in ui.glob('se*.json'):
  j=json.loads(f.read_text());assert j['num_insts']==j['num_stitched'];w=j['wave'];ins=w['instructions'];ops=[code[x[4]][0] for x in ins];ids.update(code[x[4]][4] for x in ins)
  assert ops[0].startswith('s_load') and ops[-1]=='s_endpgm'
  mma=[x[0]+x[2] for x,o in zip(ins,ops) if 'wmma' in o]
  events.extend([(w['begin'],1),(w['end'],-1)])
  if not mma:sent+=1;continue
  real_events.extend([(w['begin'],1),(w['end'],-1)])
  assert len(mma) in (n,n//2),(f,len(mma))
  wave_stage=stage if len(mma)==n else stage//2
  gaps.extend(mma[k]-mma[k-1] for k in range(wave_stage,len(mma),wave_stage))
  local=collections.Counter();opcounts=collections.Counter()
  for x,o in zip(ins,ops):
   opcounts[o.split()[0]]+=1
   cat=('WMMA' if 'wmma' in o else 'LDS_read' if o.startswith(('ds_read','ds_load')) else 'LDS_write' if o.startswith(('ds_write','ds_store')) else 'wait_barrier' if 'wait' in o or 'barrier' in o else 'VMEM' if o.startswith(('global_','flat_','buffer_')) else 'VALU_integer_address' if o.startswith('v_') and any(t in o for t in ['_u32','_i32','_b32','_b16','_u16','_b64']) else 'VALU_float_other' if o.startswith('v_') else 'SALU_other')
   mix[cat]+=1;local[cat]+=1;stalls[cat]+=x[2]
  perwave.append(dict(local))
  b=[x for x,o in zip(ins,ops) if 'barrier' in o];barriers.append(len(b));barrier_stall.extend(x[2] for x in b)
  waves.append({'file':f.name,'begin':w['begin'],'end':w['end'],'duration':w['end']-w['begin'],'WMMA':len(mma),'stage_gaps_raw_ticks':[mma[k]-mma[k-1] for k in range(wave_stage,len(mma),wave_stage)],'instruction_population':dict(local),'opcode_population':dict(opcounts)})
 assert waves and all(objs[i] in expected_hashes for i in ids)
 cur=peak=0
 for t,d in sorted(events,key=lambda x:(x[0],x[1])):cur+=d;peak=max(peak,cur)
 rcur=rpeak=0
 for t,d in sorted(real_events,key=lambda x:(x[0],x[1])):rcur+=d;rpeak=max(rpeak,rcur)
 row=next(x for x in rows if int(x['Dispatch_Id'])==dispatch)
 res.append({'role':role,'dispatch':dispatch,'kernel':row['Kernel_Name'],'code_object_hashes':[objs[i] for i in ids],'complete_real_waves':len(waves),'complete_sentinel_waves':sent,'peak_recorded_resident_waves_including_sentinels':peak,'peak_recorded_real_wave_overlap':rpeak,'real_wave_duration_raw_ticks':stats([w['duration'] for w in waves]),'K_stage_frontier_gap_raw_ticks':stats(gaps),'barriers_per_real_wave':stats(barriers),'barrier_stall_field_raw_ticks':stats(barrier_stall),'instruction_entries_total':dict(mix),'instruction_entries_per_real_wave':{k:v/len(waves) for k,v in mix.items()},'instruction_stall_field_sum_raw_ticks':dict(stalls),'per_wave_instruction_populations':perwave,'tail_classification':'576-WMMA waves are partial-WN q341 tail (2 active TN versus4). 1152-WMMA waves include full tiles and the full-WN portion of tail; cannot separate these without tile IDs.','wave_classes':{str(nn):{'count':sum(w['WMMA']==nn for w in waves),'duration_raw_ticks':stats([w['duration'] for w in waves if w['WMMA']==nn]),'frontier_gap_raw_ticks':stats([g for w in waves if w['WMMA']==nn for g in w['stage_gaps_raw_ticks']]),'opcode_entries_per_wave':{k:sum(w['opcode_population'].get(k,0) for w in waves if w['WMMA']==nn)/sum(w['WMMA']==nn for w in waves) for k in sorted({k for w in waves for k in w['opcode_population']})},'instruction_entries_per_wave':{k:sum(w['instruction_population'].get(k,0) for w in waves if w['WMMA']==nn)/sum(w['WMMA']==nn for w in waves) for k in mix}} for nn in (1152,576)},'waves':waves})
raw={f.name:f.stat().st_size for f in c.glob('*.att')};assert len(raw)==2 and all(v<67108864 for v in raw.values())
log=(p/'capture-driver.log').read_text();assert 'PASS fixed_Q2_down q341 modenumerical' in log
warnings=[x for x in log.splitlines() if re.search(r'overflow|truncat|dropped|unknown|unsupported',x,re.I)];assert not warnings,warnings
maps=(p/'loaded-runtime-maps.txt').read_text();assert '/opt/rocm/lib/libamdhip64.so.7.2.53211' in maps and '/opt/rocm/lib/libhsa-runtime64.so.1.18.0' in maps
out={'scope':'One selected CU1/SIMD0. Raw ticks only; wave count does not prove CTA count. Stall fields overlap across waves; not wall fractions.','expected_dispatch_id_correction':'Plan guessed1/2. Runtime copies/fills occupy IDs1-11; first named baseline/candidate are12/13. Verified trace names; no rerun.','native_runtime_verified':True,'numerical_and_immutable_oracles':'PASS','raw_ATT_bytes':raw,'warnings':warnings,'dispatches':res}
(p/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
for r in res:print({k:v for k,v in r.items() if k not in ['waves','kernel','code_object_hashes']})
