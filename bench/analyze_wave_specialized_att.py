#!/usr/bin/env python3
"""Offline selected-CU wave-role timelines, not additive device-wall stalls."""
import argparse,collections,csv,hashlib,json,pathlib,statistics,subprocess
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);p.add_argument('--frozen',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--consumer-wmma',type=int,default=5120);a=p.parse_args();root=a.artifact
trace=list(csv.DictReader((root/'paired_kernel_trace.csv').open()));result={'scope':'CU1/SIMD0/SE0 sampled complete waves; ATT instruction-timeline units, not devicewall fractions.','arms':{}}
for dispatch,name in [(5,'baseline'),(6,'specialized')]:
 row=next(r for r in trace if int(r['Dispatch_Id'])==dispatch);assert ('baseline_gu_raw' if dispatch==5 else 'compact_gu_wave_specialized_probe') in row['Kernel_Name']
 ordinal=sum(('baseline_gu_raw' if dispatch==5 else 'compact_gu_wave_specialized_probe') in r['Kernel_Name'] for r in trace if int(r['Dispatch_Id'])<=dispatch);assert ordinal==1
 ui=next(root.glob(f'ui_output*dispatch_{dispatch}'));code=json.loads((ui/'code.json').read_text())['code'];groups=collections.defaultdict(list);pc_by_role=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0,0]));problems=[]
 for path in sorted(ui.glob('se*wv*.json')):
  d=json.loads(path.read_text());w=d['wave'];ins=w['instructions'];decoded=[code[i[4]] for i in ins];n=sum('wmma' in c[0] for c in decoded);role='producer' if n==0 and dispatch==6 else 'consumer'
  assert n in ({5120} if dispatch==5 else {0,a.consumer_wmma})
  if len(ins)!=d['num_insts'] or d['num_insts']!=d['num_stitched'] or decoded[-1][0]!='s_endpgm':problems.append(path.name)
  assert (w['cu'],w['simd'])==(1,0)
  bars=[i for i,c in zip(ins,decoded) if c[0].startswith('s_barrier')];assert len(bars)==161
  durations=[bars[i][0]-(bars[i-1][0]+bars[i-1][3]) for i in range(1,len(bars))]
  v={'file':path.name,'begin':w['begin'],'end':w['end'],'duration':d['duration'],'instruction_count':len(ins),'WMMA':n,'stage_nonbarrier_intervals':durations,'barrier_latencies':[i[3] for i in bars[1:]],'seed_barrier':[bars[0][0],bars[0][0]+bars[0][3]],'first_stage_barrier_arrivals':[i[0] for i in bars[1:5]],'stage_barrier_complete':[i[0]+i[3] for i in bars[1:5]]};groups[role].append(v)
  for i,c in zip(ins,decoded):
   pc=hex(c[5]);v=pc_by_role[role][(pc,c[0])];v[0]+=1;v[1]+=i[2];v[2]+=i[3]
 roles={}
 for role,vs in groups.items():
  events=pc_by_role[role];top=sorted(events.items(),key=lambda x:x[1][1],reverse=True)[:16]
  categories=collections.Counter()
  for (_,op),(hits,_,_) in events.items():
   kind='WMMA' if 'wmma' in op else 'other_VALU' if op.startswith('v_') else 'VMEM_load' if op.startswith(('global_load','flat_load','buffer_load')) else 'LDS_load' if op.startswith(('ds_load','ds_read')) else 'LDS_store' if op.startswith(('ds_store','ds_write')) else 'wait' if op.startswith('s_wait') else 'barrier' if 'barrier' in op else 'other_control'
   categories[kind]+=hits
  roles[role]={'dynamic_decoded_entries':dict(categories),'waves':len(vs),'WMMA_total':sum(v['WMMA'] for v in vs),'median_wave_duration':statistics.median(v['duration'] for v in vs),'median_instruction_count':statistics.median(v['instruction_count'] for v in vs),'median_stage_nonbarrier_interval':statistics.median(t for v in vs for t in v['stage_nonbarrier_intervals']),'median_stage_barrier_latency':statistics.median(t for v in vs for t in v['barrier_latencies']),'top_stall_PCs':[{'PC':pc,'instruction':op,'hits':h,'stall_units':s,'latency_units':l,'stall_per_hit':s/h} for (pc,op),(h,s,l) in top],'wave_timelines':vs}
 stats=list(csv.DictReader(next(root.glob(f'stats*dispatch_{dispatch}.csv')).open()));csvwmma=sum(int(x['Hitcount']) for x in stats if 'wmma' in x['Instruction']);assert csvwmma==sum(v['WMMA_total'] for v in roles.values())
 ev=[]
 for role,vs in groups.items():
  for v in vs:ev.extend([(v['begin'],1,role),(v['end'],-1,role)])
 ev.sort();active=collections.Counter();peak=collections.Counter();hist=collections.Counter();last=ev[0][0]
 for t,delta,role in ev:
  hist[sum(active.values())]+=t-last;active[role]+=delta;last=t
  for key,n in active.items():peak[key]=max(peak[key],n)
  peak['total']=max(peak['total'],sum(active.values()))
 concurrency={'max':dict(peak),'time_by_concurrent_wave_count':dict(hist),'scope':'Observed complete CU1/SIMD0 wavebegin/end intervals, not CTAcount or wholedeviceoccupancy.'}
 result['arms'][name]={'observed_simd_wave_concurrency':concurrency,'selected_dispatch':dispatch,'matching_ordinal':ordinal,'kernel':row['Kernel_Name'],'grid':{k:row[k] for k in ['Grid_Size_X','Workgroup_Size_X','LDS_Block_Size','Scratch_Size']},'roles':roles,'integrity_problems':problems,'observed_waves_complete':not problems,'raw_bytes':next(root.glob(f'*_0_{dispatch}.att')).stat().st_size,'code_json_sha256':hashlib.sha256((ui/'code.json').read_bytes()).hexdigest()}
# Capture object2 contains the fixture kernels; full .text identity matters.
for name,path in [('frozen',a.frozen),('captured',root/'paired_gfx1151_code_object_id_2.out')]:
 out=root/(name+'.text');subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objcopy','--dump-section','.text='+str(out),str(path)],check=True,capture_output=True)
 result[name+'_text_sha256']=hashlib.sha256(out.read_bytes()).hexdigest()
assert result['frozen_text_sha256']==result['captured_text_sha256']
result['limitations']=['Producer0-WMMA waves are useful work, not sentinels. All observed waves have161barriers and end normally.','Wave residence/stall values overlap across waves; do not sum them into kernel/device idle fractions.','No workgroup IDs are exposed here: wave-role medians cannot establish exact CTA-paired barrier arrival order.','Only selected CU1/SIMD0 is instruction-traced; unobserved producer/consumer residency and otherSIMD overlap are not inferred.','The same1.31MB activation owner is cache-friendly; no actualfullFFN/TPS implication.']
a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
