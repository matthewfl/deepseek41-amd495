#!/usr/bin/env python3
"""Top full-WMMA-wave wait sites; raw fields overlap and are not exclusive latency."""
import pathlib,json,collections
p=pathlib.Path.home()/'.cache/ds41-runs/q2-xor-q341-att-v1/capture';out={}
for d in [12,13]:
 u=next(p.glob(f'ui_output*_dispatch_{d}'));c=json.loads((u/'code.json').read_text())['code'];stall=collections.Counter();contexts={};count=0
 for f in u.glob('se*.json'):
  j=json.loads(f.read_text());ins=j['wave']['instructions']
  if sum('wmma' in c[x[4]][0] for x in ins)!=1152:continue
  count+=1
  for z,x in enumerate(ins):
   op=c[x[4]][0]
   if 'wait' in op or 'barrier' in op:
    stall[x[4]]+=x[2];contexts[x[4]]=[c[y[4]][0]for y in ins[max(0,z-4):z+3]]
 out[str(d)]={'full_WMMA_wave_count':count,'top_sites':[{'code_index':i,'PC':c[i][5],'op':c[i][0],'sum_stall_raw_ticks':v,'stall_raw_ticks_per_sampled_wave':v/count,'context':contexts[i]}for i,v in stall.most_common(8)]}
(p.parent/'top-waits.json').write_text(json.dumps(out,indent=2)+'\n')
