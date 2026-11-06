#!/usr/bin/env python3
"""Offline full-work Q_B wave phases; no hardware idle or exclusive-latency claim."""
import argparse,pathlib,json,collections,hashlib,numpy as np
ap=argparse.ArgumentParser();ap.add_argument('iree_ui',type=pathlib.Path);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args()
baseline=pathlib.Path.home()/'.cache/ds41-runs/dense-qb-rocblas-att/ui_output_agent_37700_dispatch_1'
def stat(v):return {'count':len(v),'min':min(v),'median':float(np.median(v)),'p90':float(np.percentile(v,90)),'max':max(v),'mean':float(np.mean(v)),'sum':sum(v)} if v else None
def analyze(ui,expected_barriers):
 code=json.loads((ui/'code.json').read_text())['code'];rows=[];excluded=[];mix=collections.Counter();pc=collections.Counter();hits=collections.Counter();context={};cad=collections.defaultdict(list)
 for f in sorted(ui.glob('se*wv*.json')):
  j=json.loads(f.read_text());w=j['wave'];ins=w['instructions'];ops=[code[x[4]][0]for x in ins];mm=[x[0]+x[2]for x,o in zip(ins,ops)if'wmma'in o]
  complete=(ops[0]=='v_lshrrev_b32_e32 v128, 2, v0' if expected_barriers==80 else code[ins[0][4]][5]==0x1df600) and ops[-1]=='s_endpgm'
  if not complete or len(mm)!=1280:excluded.append({'file':f.name,'WMMA':len(mm),'entry':ops[0],'end':ops[-1]});continue
  stores=[x[0]+x[2]for x,o in zip(ins,ops)if o.startswith(('buffer_store','global_store','flat_store'))];assert stores
  bars=sum('barrier'in o for o in ops);assert bars==expected_barriers,(f,bars)
  local=collections.Counter()
  for i,(x,o)in enumerate(zip(ins,ops)):
   cat='WMMA'if'wmma'in o else'LDS_read'if o.startswith(('ds_load','ds_read'))else'LDS_write'if o.startswith(('ds_store','ds_write'))else'VMEM_load'if'load'in o and o.startswith(('buffer_','global_','flat_'))else'VMEM_store'if'store'in o and o.startswith(('buffer_','global_','flat_'))else'barrier'if'barrier'in o else'wait'if'wait'in o else'other_VALU'if o.startswith('v_')else'SALU_control_other'
   mix[cat]+=1;local[cat]+=1
   if 'wait'in o or'barrier'in o:
    pc[x[4]]+=x[2];hits[x[4]]+=1;context[x[4]]=ops[max(0,i-4):i+3]
  for i,(t,nt)in enumerate(zip(mm,mm[1:])):cad['K32_frontier'if i%32==31 else'K16_frontier'if i%16==15 else'within_K16'].append(nt-t)
  rows.append({'file':f.name,'begin':w['begin'],'end':w['end'],'lifetime':w['end']-w['begin'],'entry_to_first_MMA':mm[0]-w['begin'],'first_to_last_MMA':mm[-1]-mm[0],'last_MMA_to_end':w['end']-mm[-1],'first_store_to_end':w['end']-stores[0],'first_store_minus_last_MMA':stores[0]-mm[-1],'instruction_counts':dict(local)})
 assert rows
 events=collections.Counter()
 for r in rows:events[r['begin']]+=1;events[r['end']]-=1
 current=peak=0
 for t,d in sorted(events.items()):current+=d;peak=max(peak,current)
 return {'UI':str(ui),'code_JSON_SHA256':hashlib.sha256((ui/'code.json').read_bytes()).hexdigest(),'complete_full_work_waves':len(rows),'excluded':excluded,'peak_recorded_complete_wave_overlap':peak,'raw_tick_phase_stats':{k:stat([r[k]for r in rows])for k in ['lifetime','entry_to_first_MMA','first_to_last_MMA','last_MMA_to_end','first_store_to_end','first_store_minus_last_MMA']},'WMMA_cadence_raw_ticks':{k:stat(v)for k,v in cad.items()},'instruction_entries_per_wave':{k:v/len(rows)for k,v in mix.items()},'top_wait_sites':[{'PC':code[i][5],'op':code[i][0],'hits':hits[i],'stall_sum_raw_ticks':v,'stall_per_wave_raw_ticks':v/len(rows),'context':context[i]}for i,v in pc.most_common(10)],'waves':rows}
result={'scope':'Different retained dispatches and contexts, not paired waves. Decoder cu=1 denotes WGP1/SIMD0 on gfx11. Raw ticks only; no frequency or wall attribution. num_insts==num_stitched is not independent completeness.','IREE':analyze(a.iree_ui,80),'retained_rocBLAS':analyze(baseline,40),'limits':['Full-work means1280 observed WMMA plus entry/end; historical baseline trace has cutoff warning outside selected complete-wave restriction.','First-to-last MMA includes useful computation, packet/LDS waits and barriers; not pure matrix execution.','Last-MMA tail excludes rounding already interleaved into final MMA. First-store tail excludes earlier rounding/address work.','K32 ordinal grouping is known IREE tile K32; baseline template K32 but instruction-order boundaries must retain source caveat.','Recorded-wave peak is not CTA count or global occupancy. Per-wave stall fields overlap among waves and are not exclusive latency.']}
a.output.write_text(json.dumps(result,indent=2)+'\n')
for name in ['IREE','retained_rocBLAS']:
 r=result[name];print(name,r['complete_full_work_waves'],r['peak_recorded_complete_wave_overlap']);print(json.dumps(r['raw_tick_phase_stats'],indent=2));print(r['instruction_entries_per_wave'])
