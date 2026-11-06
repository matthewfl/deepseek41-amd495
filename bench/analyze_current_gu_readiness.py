#!/usr/bin/env python3
"""Offline simultaneous recorded-wave predicates, raw ATT ticks only."""
import argparse,json,pathlib,collections,numpy as np
p=argparse.ArgumentParser();p.add_argument('capture',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();u=next(a.capture.glob('ui_output*'));c=json.loads((u/'code.json').read_text())['code'];allw=[json.loads(f.read_text())['wave'] for f in u.glob('se*wv*.json')];real=[w for w in allw if sum('wmma' in c[x[4]][0] for x in w['instructions'])==5120];assert len(real)==4
lo=min(w['begin'] for w in allw);hi=max(w['end'] for w in allw);n=hi-lo
resident=np.zeros(n+1,np.int16);realresident=np.zeros(n+1,np.int16);issued=np.zeros(n,bool);vm=np.zeros(n+1,np.int16);ld=np.zeros(n+1,np.int16);stages=np.full((4,n),-1,np.int16);core=np.zeros(n+1,np.int16);front=[];pc=collections.defaultdict(lambda:[0,0]);expected=set()
for w in allw:
 resident[w['begin']-lo]+=1;resident[w['end']-lo]-=1;expected|={(w['begin'],w['slot'],1),(w['end'],w['slot'],0)}
 for t,_,s,d,i in w['instructions']:issued[t+s-lo]=True
for wi,w in enumerate(real):
 realresident[w['begin']-lo]+=1;realresident[w['end']-lo]-=1
 ins=w['instructions'];mma=[t+s for t,_,s,d,i in ins if 'wmma' in c[i][0]];core[mma[0]-lo]+=1;core[mma[-1]-lo]-=1
 for stage in range(80):stages[wi,mma[stage*64]-lo:mma[stage*64+63]-lo+1]=stage
 for stage in range(1,80):front.append(mma[stage*64]-mma[stage*64-1])
 for t,_,s,d,i in ins:
  op=c[i][0];pc[i][0]+=1;pc[i][1]+=s
  if s and op.startswith('s_waitcnt vmcnt'):vm[t-lo]+=1;vm[t+s-lo]-=1
  if s and (op.startswith('s_waitcnt lgkmcnt') or 'wmma' in op):ld[t-lo]+=1;ld[t+s-lo]-=1
resident=np.cumsum(resident[:-1]);rr=np.cumsum(realresident[:-1]);co=np.cumsum(core[:-1]);vm=np.cumsum(vm[:-1]);ld=np.cumsum(ld[:-1]);strict=(resident==4)&(rr==4);inside=strict&(co==4);same=inside&(stages[0]>=0)&np.all(stages==stages[0],axis=0)
o=json.loads((u/'occupancy.json').read_text());recorded=set()
for row in o['0']:
 r=dict(zip(o['occupancy_fields'],row))
 if (r['cu'],r['simd'])==(1,0):recorded.add((r['time'],r['wave_id'],r['start']))
assert recorded==expected
r={'scope':'CURRENT cached-scale selector; all recorded target CU1/SIMD0 lifetimes including sentinels crosschecked; no global readiness/idle inference','raw_ticks_only':True,'observed_real_waves':4,'observed_sentinel_waves':len(allw)-4,'recorded_occupancy_events':len(recorded),'predicates':{},'K64_frontier_gap_ticks':{'count':len(front),'p50':float(np.percentile(front,50)),'p90':float(np.percentile(front,90)),'p99':float(np.percentile(front,99)),'max':max(front)},'top_real_preissue_stall_PCs':[{'PC':hex(c[i][5]),'op':c[i][0],'hits':v[0],'stall_sum':v[1]} for i,v in sorted(pc.items(),key=lambda z:z[1][1],reverse=True)[:20]],'limits':['issue=time+stall schema consistent with retained SDK analysis; duration includes prior execution','No decoded issue is not pipeline inactivity','All resident means all recorded waves on target SIMD only','Strict sameK stage means all four between first and last WMMA of identical64WMMA stage; excludes cross-stage decoder frontier','VMEM wait category includes mixedLGKM wait; no independent latency attribution','different dispatch/population/source prevents old vs current absolute timing causality']}
for name,mask in [('strict_four_real',strict),('all_four_WMMA_core',inside),('all_four_same_K64_core',same)]:
 r['predicates'][name]={'ticks':int(mask.sum()),'no_decoded_successful_issue_ticks':int((mask&~issued).sum()),'all_four_explicit_VMEM_preissue_wait_ticks':int((mask&(vm==4)).sum()),'all_four_LGKM_or_WMMA_preissue_stall_ticks':int((mask&(ld==4)).sum())}
# Exact cadence classes use the previous WMMA ordinal within each complete wave.
cad=collections.defaultdict(list);allmma=[];wissues=[]
for wi,w in enumerate(real):
 ts=[t+stall for t,_,stall,d,i in w['instructions'] if 'wmma' in c[i][0]];wissues.append(ts)
 for k,(x,y) in enumerate(zip(ts,ts[1:])):cad['K64_boundary' if k%64==63 else 'K16_boundary' if k%16==15 else 'within16'].append(y-x)
 allmma.extend((t,wi,k) for k,t in enumerate(ts))
def describe(v):return {'count':len(v),'p50':float(np.percentile(v,50)),'p90':float(np.percentile(v,90)),'p99':float(np.percentile(v,99)),'max':max(v)}
r['perwave_successful_WMMA_cadence_ticks']={k:describe(v) for k,v in cad.items()}
allmma.sort();gaps=[]
for (t,wi,k),(nt,nwi,nk) in zip(allmma,allmma[1:]):
 if nt-t<1000:continue
 if not all(w['begin']<=t and w['end']>nt for w in real):continue
 context=[]
 for ri,w in enumerate(real):
  nxt=int(np.searchsorted(wissues[ri],t,side='right'));future=next((x for x in w['instructions'] if x[0]+x[2]>t),None)
  context.append({'wave':ri,'next_WMMA_ordinal':nxt,'next_WMMA_mod64':nxt%64,'next_stage':nxt//64,'next_successful_instruction_PC':hex(c[future[4]][5]) if future else None,'next_op':c[future[4]][0] if future else None})
 gaps.append({'from_tick':t,'to_tick':nt,'ticks':nt-t,'next_wave':nwi,'next_WMMA_ordinal':nk,'four_wave_next_context':context})
r['largest_pooled_WMMA_gaps_with_four_real_lifetimes']=sorted(gaps,key=lambda z:z['ticks'],reverse=True)[:12]

a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['predicates']));print(r['K64_frontier_gap_ticks'])
