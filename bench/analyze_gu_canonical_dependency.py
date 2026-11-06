#!/usr/bin/env python3
"""Offline fixed canonical GU trace; no readiness inferred from absent issue."""
import pathlib,json,collections,hashlib,numpy as np
p=pathlib.Path.home()/'.cache/ds41-runs/compact-k32-sequential-att-v1';u=next((p/'capture').glob('ui_output*_dispatch_16'));c=json.loads((u/'code.json').read_text())['code'];waves=[json.loads(f.read_text())for f in u.glob('se*.json')];assert len(waves)==16
lo=min(j['wave']['begin']for j in waves);hi=max(j['wave']['end']for j in waves);size=hi-lo+1
arr={k:np.zeros(size,np.int16)for k in ['resident','vm','ld','frontier']};issued=np.zeros(size,bool);pc=collections.Counter();hits=collections.Counter();ctx={};counts=collections.Counter();cad=collections.defaultdict(list);fronts=[];life=[];waitsum=collections.Counter()
def span(k,a,b):arr[k][a-lo]+=1;arr[k][b-lo]-=1
def stat(x):return {'count':len(x),'sum':int(sum(x)),'mean':float(np.mean(x)),'p50':float(np.percentile(x,50)),'p90':float(np.percentile(x,90)),'max':int(max(x))}
for j in waves:
 assert j['num_insts']==j['num_stitched'];w=j['wave'];ins=w['instructions'];ops=[c[x[4]][0]for x in ins];assert ops[0].startswith('s_load')and ops[-1]=='s_endpgm';mma=[x[0]+x[2]for x,o in zip(ins,ops)if 'wmma' in o];assert len(mma)==5120
 life.append(w['end']-w['begin']);span('resident',w['begin'],w['end'])
 for i,(a,b)in enumerate(zip(mma,mma[1:])):
  cat='K64_frontier'if i%64==63 else 'K16_frontier'if i%16==15 else 'within_K16';cad[cat].append(b-a)
  if cat=='K64_frontier':span('frontier',a,b);fronts.append(b-a)
 for z,(x,o)in enumerate(zip(ins,ops)):
  t,_,s,_,idx=x;issued[t+s-lo]=True;opcode=o.split()[0];counts[opcode]+=1
  if s and o.startswith('s_waitcnt vmcnt'):span('vm',t,t+s)
  if s and (o.startswith('s_waitcnt lgkmcnt')or 'wmma'in o):span('ld',t,t+s)
  if 'wait'in o or 'barrier'in o:
   pc[idx]+=s;hits[idx]+=1;ctx[idx]=ops[max(0,z-4):z+3];waitsum[opcode]+=s
for k in arr:arr[k]=np.cumsum(arr[k])
r=arr['resident'];active=r>0;four=r==4;noissue=~issued
pred={}
for name,m in [('any_real_resident',active),('exactly_four_real',four)]:
 pred[name]={'ticks':int(m.sum()),'no_decoded_issue_ticks':int((m&noissue).sum()),'all_recorded_in_explicit_VMEM_wait':int((m&(arr['vm']==r)).sum()),'all_recorded_in_explicit_LGKM_or_WMMA_stall':int((m&(arr['ld']==r)).sum()),'all_recorded_between_K64_stages':int((m&(arr['frontier']==r)).sum())}
result={'scope':'Current c382 canonical GU, saved q128 full-output dispatch16; no capture/build/GPU.16 complete full-work5120-WMMA waves. Selected gfx11 decoder target cu=1 denotes WGP1/SIMD0. num_insts==num_stitched is metadata sanity, not independent completeness.','trace_code_SHA256':hashlib.sha256((u/'code.json').read_bytes()).hexdigest(),'wave_lifetime_raw_ticks':stat(life),'WMMA_cadence_raw_ticks':{k:stat(v)for k,v in cad.items()},'per_wave_K64_frontier_span_raw_ticks':sum(fronts)/len(waves),'instruction_entries_per_wave':{k:v/len(waves)for k,v in counts.items()},'predicates':pred,'top_wait_sites':[{'code_index':i,'PC':c[i][5],'op':c[i][0],'hits':hits[i],'stall_sum_raw_ticks':v,'stall_per_wave_raw_ticks':v/len(waves),'context':ctx[i]}for i,v in pc.most_common(12)],'limitations':['No decoded issue is not hardware idle or compute readiness. No register operand-ready timestamps or full scheduler arbitration state.','Between K-stage MMA frontiers includes loads/codec/publication/barriers; deleting this span is not realizable independent work removal.','Wait fields overlap among waves and are not exclusive elapsed latency. No global utilization or serving speedup inferred.','Full-output diagnostic has a different epilogue from hidden-only timing; K-stage instruction behavior is the intended scope.']}
out=p/'canonical-gu-dependency.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k not in ['instruction_entries_per_wave','top_wait_sites']},indent=2));print(json.dumps(result['top_wait_sites'][:6],indent=2))
