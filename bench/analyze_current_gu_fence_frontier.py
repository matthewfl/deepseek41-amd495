#!/usr/bin/env python3
"""Current GU K64 boundary instruction observations; CPU-only."""
import argparse,collections,json,pathlib
p=argparse.ArgumentParser();p.add_argument('capture',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();u=next(a.capture.glob('ui_output*'));c=json.loads((u/'code.json').read_text())['code'];pcs=collections.defaultdict(lambda:[0,0]);examples=[];keys={0x519200,0x519204,0x519208,0x518ba4,0x518ba8,0x518bac}
for f in u.glob('se*.json'):
 w=json.loads(f.read_text())['wave'];ins=w['instructions'];mi=[i for i,x in enumerate(ins) if 'wmma' in c[x[4]][0]]
 if len(mi)!=5120:continue
 for stage in range(1,80):
  sub=ins[mi[stage*64-1]+1:mi[stage*64]];last=ins[mi[stage*64-1]];nxt=ins[mi[stage*64]];chain=[]
  for x in sub:
   pc=c[x[4]][5];pcs[pc][0]+=1;pcs[pc][1]+=x[2]
   if pc in keys:chain.append({'PC':hex(pc),'op':c[x[4]][0],'first':x[0],'success':x[0]+x[2],'stall':x[2]})
  if stage==47:examples.append({'wave':w['id'],'stage':stage,'previous_WMMA_issue':last[0]+last[2],'next_WMMA_issue':nxt[0]+nxt[2],'fence_chain':chain})
def entry(k,v):return {'PC':hex(k),'op':next(x[0] for x in c if x[5]==k),'hits':v[0],'stall_sum':v[1]}
r={'scope':'four real waves79K64boundaries; between last prior WMMA and first next WMMA; raw overlapping decoder fields','key_boundary_PCs':[entry(k,v) for k,v in pcs.items() if k in keys],'largest_gap_stage47_examples':examples,'all_boundary_top_stall_PCs':[entry(k,v) for k,v in sorted(pcs.items(),key=lambda x:x[1][1],reverse=True)[:15]],'caveat':'barrier rendezvous may delay following instruction without own stall field; no wall/globalidle attribution or proof legal removal'};a.output.write_text(json.dumps(r,indent=2)+'\n')
