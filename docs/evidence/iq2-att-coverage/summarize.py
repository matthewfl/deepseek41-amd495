import json,collections
from pathlib import Path
p=Path('/home/llm-server/.cache/ds41-runs/iq2-raw32scale-sroa-att/ui_output_agent_49988_dispatch_8');code=json.load(open(p/'code.json'))['code'];categories=collections.defaultdict(list);states=collections.defaultdict(list);presence=[];wmma=0;wmma_exec=collections.Counter();identities=set();wavecycles=0
for f in sorted(p.glob('se*_sm*_sl*_wv*.json')):
 w=json.load(open(f))['wave'];identities.add((w['cu'],w['simd']));presence.append((w['begin'],w['end']));wavecycles+=w['end']-w['begin'];time=w['begin']
 for kind,d in w['timeline']:states[kind].append((time,time+d));time+=d
 assert time==w['end']
 for t,cat,stall,d,line in w['instructions']:
  assert d>=stall>=0
  if d>stall:categories[cat].append((t+stall,t+d))
  if 'v_wmma_' in code[line][0]:wmma+=1;wmma_exec[d-stall]+=1
lo=min(a for a,b in presence);hi=max(b for a,b in presence)
def union(v):
 v=sorted(v);last=lo;total=0
 for a,b in v:
  a=max(a,lo,last);b=min(b,hi)
  if b>a:total+=b-a;last=b
 return total
all_exec=[i for cat,v in categories.items() if cat!=9 for i in v]
other=[]
for f in p.glob('other_simd*.json'):other+=json.load(open(f))['instructions']
result={'scope':'candidate selected CU1 SIMD0 ONLY; not physical/global busy','identities':sorted(identities),'observed_waves':len(presence),'begin':lo,'end':hi,'envelope_cycles':hi-lo,'presence_union':union(presence),'sum_wave_lifetimes':wavecycles,'nonIMMED_execution_token_union':union(all_exec),'nonIMMED_execution_token_complement':hi-lo-union(all_exec),'by_category_execution_union':{str(k):union(v) for k,v in categories.items()},'timeline_state_union':{str(k):union(v) for k,v in states.items()},'wmma_count':wmma,'wmma_duration_minus_stall_hist':dict(wmma_exec),'other_simd_categories_counts':dict(collections.Counter(x[2] for x in other))}
print(json.dumps(result,indent=2));Path('/home/llm-server/.cache/ds41-runs/att-schema-audit/candidate-summary.json').write_text(json.dumps(result,indent=2)+'\n')
