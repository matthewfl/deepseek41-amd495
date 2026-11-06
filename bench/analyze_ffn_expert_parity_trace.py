#!/usr/bin/env python3
"""Reconstruct whole bulk packets by input/combine signature and stream IDs."""
import csv,json,pathlib,re,statistics,sys
p=pathlib.Path(sys.argv[1]);rows=list(csv.DictReader((p/'parity_kernel_trace.csv').open()))
for r in rows:r.update(start=int(r['Start_Timestamp']),end=int(r['End_Timestamp']))
rows.sort(key=lambda r:r['start']);log=(p/'driver.log').read_text();assert 'PASS full_FFN_expert_parity' in log
windows=[(int(m),int(c)) for m,c in re.findall(r'WINDOW mode(\d) count(\d+)',log)];modes=[0,1,2,0,0,1,2]+[m for m,c in windows for _ in range(c)]
starts=[r for r in rows if '::ds41_bulk_input(' in r['Kernel_Name']];ends=[r for r in rows if '::ds41_bulk_combine(' in r['Kernel_Name']];assert len(starts)==len(ends)==len(modes)
def intervals(rs):return sorted((r['start'],r['end']) for r in rs)
def union(xs):
 out=[]
 for a,b in sorted(xs):
  if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
  else:out.append((a,b))
 return out
def duration(xs):return sum(b-a for a,b in union(xs))/1e6
def intersect(xs,ys):return duration([(max(a,c),min(b,d)) for a,b in xs for c,d in ys if max(a,c)<min(b,d)])
window_for_packet={};cursor=7
for wi,(m,c) in enumerate(windows):
 for j in range(c):window_for_packet[cursor+j]=wi
 cursor+=c
packets=[];events=[]
for ix,(a,b,m) in enumerate(zip(starts,ends,modes)):
 assert a['start']<b['end'];assert ix==len(starts)-1 or b['end']<starts[ix+1]['start']
 rs=[r for r in rows if r['start']>=a['start'] and r['end']<=b['end']];gu=[r for r in rs if 'mmb_' in r['Kernel_Name'] and 'routed_glu_kernel<' in r['Kernel_Name']];down=[r for r in rs if 'mmb_' in r['Kernel_Name'] and 'routed_kernel<' in r['Kernel_Name']]
 assert len(gu)==len(down)==(2 if m==0 else 4)
 assert all(('mmb_parity_' in r['Kernel_Name'])==(m!=0) for r in gu+down)
 main=a['Stream_Id'];assert all(r['Stream_Id']==main for r in gu)
 if m==2:
  de=[r for r in down if r['Stream_Id']!=main];do=[r for r in down if r['Stream_Id']==main];assert len(de)==len(do)==2;assert len(set(r['Stream_Id'] for r in de))==1
 else:assert all(r['Stream_Id']==main for r in down);de=down[:2] if m else [];do=down[2:] if m else down
 ge=gu[:2] if m else [];go=gu[2:] if m else gu
 # Exact native signatures establish one complete packet and serialized join.
 native=[r for r in rs if 'ds41_bulk_native_' in r['Kernel_Name']];assert len(native)==5
 if m==2:assert min(r['start'] for r in native)>=max(r['end'] for r in de+go)
 shared=[r for r in rows if 'Cijk_' in r['Kernel_Name'] and r['end']<=a['start'] and (ix==0 or r['start']>=ends[ix-1]['end'])]
 if ix>=7:assert len(shared)==7 # four member router GEMMs plus three shared G/U/down GEMMs
 shared=shared[-3:]
 rec={'window':window_for_packet.get(ix),'native_controls_ms':[(r['Kernel_Name'].split('::')[-1].split('(')[0],(r['end']-r['start'])/1e6) for r in native],'shared_gemm_ms':[(r['end']-r['start'])/1e6 for r in shared],'packet':ix,'mode':m,'phase':'timing' if ix>=7 else 'gate_or_warmup','main_stream':main,'compact_streams':sorted(set(r['Stream_Id'] for r in gu+down)),'bulk_span_ms':(b['end']-a['start'])/1e6,'gu_sum_ms':duration(intervals(gu)),'down_sum_ms':duration(intervals(down)),'gu_even_ms':duration(intervals(ge)),'gu_odd_ms':duration(intervals(go)),'down_even_ms':duration(intervals(de)),'down_odd_ms':duration(intervals(do)),'oddGU_evenDown_intersection_ms':intersect(intervals(go),intervals(de)),'oddGU_evenDown_union_ms':duration(intervals(go+de)),'family_durations_ms':{}}
 for r in gu+down:
  key=('GU' if r in gu else 'DOWN')+('_BIG' if '<128, 128,' in r['Kernel_Name'] else '_SMALL');rec['family_durations_ms'].setdefault(key,[]).append((r['end']-r['start'])/1e6)
 rec['stage_ms']={}
 for label,rr in [('GUeven',ge),('GUodd',go),('DownEven',de),('DownOdd',do)]:
  for r in rr:rec['stage_ms'][label+('_BIG' if '<128, 128,' in r['Kernel_Name'] else '_SMALL')]=(r['end']-r['start'])/1e6
 packets.append(rec)
 for r in rs:
  events.append({'name':r['Kernel_Name'],'cat':f'mode{m}', 'ph':'X','ts':r['start']/1000,'dur':(r['end']-r['start'])/1000,'pid':1,'tid':int(r['Stream_Id']),'args':{'packet':ix,'mode':m,'dispatch':r['Dispatch_Id']}})
summary={}
for m in range(3):
 ps=[r for r in packets if r['mode']==m and r['phase']=='timing'];summary[m]={k:statistics.median(r[k] for r in ps) for k in ['bulk_span_ms','gu_sum_ms','down_sum_ms','gu_even_ms','gu_odd_ms','down_even_ms','down_odd_ms','oddGU_evenDown_intersection_ms','oddGU_evenDown_union_ms']};summary[m]['timed_packets']=len(ps)
window_summary=[]
for wi,(m,c) in enumerate(windows):
 ps=[r for r in packets if r['window']==wi];assert len(ps)==c
 ws={'window':wi,'mode':m,'packets':[r['packet'] for r in ps]}
 for k in ['bulk_span_ms','gu_sum_ms','down_sum_ms','oddGU_evenDown_intersection_ms']:ws[k]=statistics.mean(r[k] for r in ps)
 ws['stage_ms']={k:statistics.mean(r['stage_ms'][k] for r in ps) for k in ps[0]['stage_ms']}
 ws['native_sum_ms']=statistics.mean(sum(t for _,t in r['native_controls_ms']) for r in ps);ws['shared_gemm_sum_ms']=statistics.mean(sum(r['shared_gemm_ms']) for r in ps);window_summary.append(ws)
result={'windows':window_summary,'scope':'kernel dispatch duration/overlap on recorded Stream_Id; not CTA co-residency or wave placement; profiled durations are not unprofiled speed predictions','packet_count':len(packets),'mode_counts':{m:modes.count(m) for m in range(3)},'median_timing_packets':summary,'packets':packets};(p/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');(p/'kernel-timeline.perfetto.json').write_text(json.dumps({'traceEvents':events})+'\n');print(json.dumps({k:v for k,v in result.items() if k!='packets'},indent=2))
